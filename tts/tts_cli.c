/* Command-line front end for the Jairis TTS engine.
 *
 * Parses flags, loads a voice style JSON, runs synthesis on CPU via ONNX,
 * and writes the result to a WAV file (explicit path or timestamped default). */

#define _POSIX_C_SOURCE 200809L

#include "tts_engine.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Relative path from repo root used to locate the project when cwd varies. */
#define JAIRIS_REPO_MARKER "tts/styles/voice-1/voice-1.json"

/* Return 1 when path exists and is readable. */
static int path_readable(const char *path) {
    return access(path, R_OK) == 0;
}

/* Join dir and relative segment into out; return 0 on success. */
static int join_path(char *out, size_t out_len, const char *dir, const char *rel) {
    int written = snprintf(out, out_len, "%s/%s", dir, rel);
    if (written < 0 || (size_t)written >= out_len) {
        return -1;
    }
    return 0;
}

/* Copy the directory containing path into out (mutates a temp copy of path). */
static int dirname_of(char *out, size_t out_len, const char *path) {
    if (!path || path[0] == '\0') {
        return -1;
    }

    char *copy = (char *)malloc(strlen(path) + 1);
    if (!copy) {
        return -1;
    }
    strcpy(copy, path);

    char *slash = strrchr(copy, '/');
    if (!slash) {
        snprintf(out, out_len, ".");
        free(copy);
        return 0;
    }
    if (slash == copy) {
        snprintf(out, out_len, "/");
    } else {
        *slash = '\0';
        snprintf(out, out_len, "%s", copy);
    }
    free(copy);
    return 0;
}

/* Walk upward from start_dir until JAIRIS_REPO_MARKER exists or root is reached. */
static int discover_repo_root_from(const char *start_dir, char *out, size_t out_len) {
    if (!start_dir || start_dir[0] == '\0') {
        return -1;
    }

    char current[PATH_MAX];
    if (snprintf(current, sizeof(current), "%s", start_dir) >= (int)sizeof(current)) {
        return -1;
    }

    char probe[PATH_MAX];
    for (int depth = 0; depth < 32; depth++) {
        if (join_path(probe, sizeof(probe), current, JAIRIS_REPO_MARKER) != 0) {
            return -1;
        }
        if (path_readable(probe)) {
            if (snprintf(out, out_len, "%s", current) >= (int)out_len) {
                return -1;
            }
            return 0;
        }

        if (strcmp(current, "/") == 0) {
            break;
        }

        char parent[PATH_MAX];
        if (dirname_of(parent, sizeof(parent), current) != 0) {
            return -1;
        }
        if (snprintf(current, sizeof(current), "%s", parent) >= (int)sizeof(current)) {
            return -1;
        }
    }

    return -1;
}

/* Find repo root using cwd and the running binary's directory. */
static int discover_repo_root(char *out, size_t out_len) {
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) && discover_repo_root_from(cwd, out, out_len) == 0) {
        return 0;
    }

    char exe_path[PATH_MAX];
    ssize_t exe_len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    if (exe_len < 0) {
        return -1;
    }
    exe_path[exe_len] = '\0';

    char exe_dir[PATH_MAX];
    if (dirname_of(exe_dir, sizeof(exe_dir), exe_path) != 0) {
        return -1;
    }
    return discover_repo_root_from(exe_dir, out, out_len);
}

/* Prefix repo-relative defaults with repo_root when the user did not override them. */
static int resolve_default_paths(
    const char *repo_root,
    int model_dir_explicit,
    int style_path_explicit,
    int output_dir_explicit,
    const char **model_dir,
    const char **style_path,
    const char **output_dir,
    char *resolved_model_dir,
    size_t resolved_model_dir_len,
    char *resolved_style_path,
    size_t resolved_style_path_len,
    char *resolved_output_dir,
    size_t resolved_output_dir_len,
    char *error,
    size_t error_len) {
    if (!model_dir_explicit) {
        if (join_path(resolved_model_dir, resolved_model_dir_len, repo_root, JAIRIS_TTS_DEFAULT_MODEL_DIR) != 0) {
            snprintf(error, error_len, "failed to resolve default model directory");
            return -1;
        }
        *model_dir = resolved_model_dir;
    }

    if (!style_path_explicit) {
        if (join_path(resolved_style_path, resolved_style_path_len, repo_root, JAIRIS_TTS_DEFAULT_STYLE_PATH) != 0) {
            snprintf(error, error_len, "failed to resolve default style path");
            return -1;
        }
        *style_path = resolved_style_path;
    }

    if (!output_dir_explicit) {
        if (join_path(resolved_output_dir, resolved_output_dir_len, repo_root, JAIRIS_TTS_DEFAULT_OUTPUT_DIR) != 0) {
            snprintf(error, error_len, "failed to resolve default output directory");
            return -1;
        }
        *output_dir = resolved_output_dir;
    }

    return 0;
}

/* Print usage text and default option values to the given stream. */
static void usage(FILE *stream, const char *program) {
    fprintf(stream,
            "Usage: %s --text TEXT [options]\n"
            "\n"
            "Options:\n"
            "  --text TEXT            Text to synthesize. Required.\n"
            "  --lang CODE            Language code. Default: %s\n"
            "  --model-dir DIR        ONNX model directory. Default: %s\n"
            "  --style PATH           Style JSON path. Default: %s\n"
            "  --output PATH          WAV output path. Overrides --output-dir.\n"
            "  --output-dir DIR       Output directory. Default: %s\n"
            "  --total-step N         Denoising steps. Default: %d\n"
            "  --speed FLOAT          Inverse duration scale. Default: %.2f\n"
            "  --seed N               Deterministic latent seed.\n"
            "  --help                 Show this help.\n",
            program,
            JAIRIS_TTS_DEFAULT_LANG,
            JAIRIS_TTS_DEFAULT_MODEL_DIR,
            JAIRIS_TTS_DEFAULT_STYLE_PATH,
            JAIRIS_TTS_DEFAULT_OUTPUT_DIR,
            JAIRIS_TTS_DEFAULT_TOTAL_STEP,
            JAIRIS_TTS_DEFAULT_SPEED);
}

/* Create a directory path and all missing parent directories (like mkdir -p). */
static int mkdir_p(const char *path, char *error, size_t error_len) {
    if (!path || path[0] == '\0') {
        snprintf(error, error_len, "output directory is empty");
        return -1;
    }

    char *copy = (char *)malloc(strlen(path) + 1);
    if (!copy) {
        snprintf(error, error_len, "out of memory creating output directory");
        return -1;
    }
    strcpy(copy, path);

    /* Walk each path component and mkdir; ignore EEXIST for existing dirs. */
    for (char *p = copy + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(copy, 0775) != 0 && errno != EEXIST) {
                snprintf(error, error_len, "failed to create directory %s: %s", copy, strerror(errno));
                free(copy);
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(copy, 0775) != 0 && errno != EEXIST) {
        snprintf(error, error_len, "failed to create directory %s: %s", copy, strerror(errno));
        free(copy);
        return -1;
    }

    free(copy);
    return 0;
}

/* Build a unique WAV path: <dir>/<voice_name>_<unix_timestamp>.wav */
static char *make_default_output_path(const char *dir, const char *voice_name) {
    time_t now = time(NULL);
    int needed = snprintf(NULL, 0, "%s/%s_%lld.wav", dir, voice_name, (long long)now);
    if (needed < 0) {
        return NULL;
    }
    char *path = (char *)malloc((size_t)needed + 1);
    if (!path) {
        return NULL;
    }
    snprintf(path, (size_t)needed + 1, "%s/%s_%lld.wav", dir, voice_name, (long long)now);
    return path;
}

/* Parse a decimal string into a signed 32-bit integer. */
static int parse_int(const char *value, const char *name, int *out) {
    char *end = NULL;
    errno = 0;
    long parsed = strtol(value, &end, 10);
    if (errno != 0 || !end || *end != '\0' || parsed < -2147483647L || parsed > 2147483647L) {
        fprintf(stderr, "Invalid %s: %s\n", name, value);
        return -1;
    }
    *out = (int)parsed;
    return 0;
}

/* Parse a decimal string into a float. */
static int parse_float(const char *value, const char *name, float *out) {
    char *end = NULL;
    errno = 0;
    float parsed = strtof(value, &end);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "Invalid %s: %s\n", name, value);
        return -1;
    }
    *out = parsed;
    return 0;
}

/* Parse a decimal string into an unsigned 64-bit integer (for --seed). */
static int parse_u64(const char *value, const char *name, unsigned long long *out) {
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(value, &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "Invalid %s: %s\n", name, value);
        return -1;
    }
    *out = parsed;
    return 0;
}

/* Entry point: parse CLI args, synthesize speech, write WAV, exit with status. */
int main(int argc, char **argv) {
    const char *model_dir = JAIRIS_TTS_DEFAULT_MODEL_DIR;
    const char *style_path = JAIRIS_TTS_DEFAULT_STYLE_PATH;
    const char *output_dir = JAIRIS_TTS_DEFAULT_OUTPUT_DIR;
    const char *output_path_arg = NULL;
    int model_dir_explicit = 0;
    int style_path_explicit = 0;
    int output_dir_explicit = 0;

    char resolved_model_dir[PATH_MAX];
    char resolved_style_path[PATH_MAX];
    char resolved_output_dir[PATH_MAX];

    JairisTtsSynthesizeOptions synth_options;
    jairis_tts_synthesize_options_defaults(&synth_options);

    /* Each flag that takes a value consumes the next argv element. */
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(stdout, argv[0]);
            return 0;
        }

        if (i + 1 >= argc) {
            fprintf(stderr, "Missing value for %s\n", arg);
            usage(stderr, argv[0]);
            return 2;
        }

        const char *value = argv[++i];
        if (strcmp(arg, "--text") == 0) {
            synth_options.text = value;
        } else if (strcmp(arg, "--lang") == 0) {
            synth_options.lang = value;
        } else if (strcmp(arg, "--model-dir") == 0) {
            model_dir = value;
            model_dir_explicit = 1;
        } else if (strcmp(arg, "--style") == 0) {
            style_path = value;
            style_path_explicit = 1;
        } else if (strcmp(arg, "--output") == 0) {
            output_path_arg = value;
        } else if (strcmp(arg, "--output-dir") == 0) {
            output_dir = value;
            output_dir_explicit = 1;
        } else if (strcmp(arg, "--total-step") == 0) {
            if (parse_int(value, "--total-step", &synth_options.total_step) != 0) {
                return 2;
            }
        } else if (strcmp(arg, "--speed") == 0) {
            if (parse_float(value, "--speed", &synth_options.speed) != 0) {
                return 2;
            }
        } else if (strcmp(arg, "--seed") == 0) {
            unsigned long long seed = 0;
            if (parse_u64(value, "--seed", &seed) != 0) {
                return 2;
            }
            /* Fixed seed makes latent noise reproducible across runs. */
            synth_options.deterministic = 1;
            synth_options.seed = (uint64_t)seed;
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg);
            usage(stderr, argv[0]);
            return 2;
        }
    }

    if (!synth_options.text) {
        fprintf(stderr, "--text is required\n");
        usage(stderr, argv[0]);
        return 2; /* usage / argument error */
    }

    char error[2048];
    error[0] = '\0';

    /* Resolve repo-relative defaults so the binary works from any cwd. */
    if (!model_dir_explicit || !style_path_explicit || !output_dir_explicit) {
        char repo_root[PATH_MAX];
        if (discover_repo_root(repo_root, sizeof(repo_root)) != 0) {
            fprintf(
                stderr,
                "Could not locate repo root (missing %s). "
                "Run from the project root or pass --style/--model-dir explicitly.\n",
                JAIRIS_REPO_MARKER);
            return 1;
        }
        if (resolve_default_paths(
                repo_root,
                model_dir_explicit,
                style_path_explicit,
                output_dir_explicit,
                &model_dir,
                &style_path,
                &output_dir,
                resolved_model_dir,
                sizeof(resolved_model_dir),
                resolved_style_path,
                sizeof(resolved_style_path),
                resolved_output_dir,
                sizeof(resolved_output_dir),
                error,
                sizeof(error)) != 0) {
            fprintf(stderr, "%s\n", error);
            return 1;
        }
    }

    /* Load voice style tensors (ttl + dp) from JSON before engine init. */
    JairisTtsStyle style;
    if (jairis_tts_style_load(style_path, &style, error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }

    char *output_path = NULL;
    if (output_path_arg) {
        output_path = strdup(output_path_arg);
        if (!output_path) {
            fprintf(stderr, "out of memory copying output path\n");
            jairis_tts_style_free(&style);
            return 1;
        }
    } else {
        /* No --output: ensure output dir exists and pick a timestamped filename. */
        if (mkdir_p(output_dir, error, sizeof(error)) != 0) {
            fprintf(stderr, "%s\n", error);
            jairis_tts_style_free(&style);
            return 1;
        }
        output_path = make_default_output_path(output_dir, jairis_tts_style_voice_name(&style));
        if (!output_path) {
            fprintf(stderr, "out of memory building output path\n");
            jairis_tts_style_free(&style);
            return 1;
        }
    }

    JairisTtsEngineConfig engine_config;
    jairis_tts_engine_config_defaults(&engine_config);
    engine_config.model_dir = model_dir;

    printf("Using CPU for inference\n");
    JairisTtsEngine *engine = NULL;
    /* Load ONNX models and config from model_dir. */
    if (jairis_tts_engine_create(&engine_config, &engine, error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        free(output_path);
        jairis_tts_style_free(&style);
        return 1;
    }

    printf("Loaded 1 voice styles\n");
    printf("Generating speech from text...\n");

    JairisTtsAudio audio;
    if (jairis_tts_synthesize(engine, &style, &synth_options, &audio, error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        jairis_tts_engine_free(engine);
        free(output_path);
        jairis_tts_style_free(&style);
        return 1;
    }

    if (jairis_tts_write_wav(output_path, &audio, error, sizeof(error)) != 0) {
        fprintf(stderr, "%s\n", error);
        jairis_tts_audio_free(&audio);
        jairis_tts_engine_free(engine);
        free(output_path);
        jairis_tts_style_free(&style);
        return 1; /* synthesis or I/O failure */
    }

    printf("Synthesis completed successfully\n");
    printf("Saved: %s\n", output_path);

    /* Release engine, style, audio buffer, and heap output path. */
    jairis_tts_audio_free(&audio);
    jairis_tts_engine_free(engine);
    free(output_path);
    jairis_tts_style_free(&style);
    return 0;
}
