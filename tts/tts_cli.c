/* Command-line front end for the Jairis TTS engine.
 *
 * Parses flags, loads a voice style JSON, runs synthesis on CPU via ONNX,
 * and writes the result to a WAV file (explicit path or timestamped default). */

#define _POSIX_C_SOURCE 200809L

#include "tts_engine.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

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
        } else if (strcmp(arg, "--style") == 0) {
            style_path = value;
        } else if (strcmp(arg, "--output") == 0) {
            output_path_arg = value;
        } else if (strcmp(arg, "--output-dir") == 0) {
            output_dir = value;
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
