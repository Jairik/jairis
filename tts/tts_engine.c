/* Jairis TTS engine: ONNX-based text-to-speech synthesis pipeline.
 *
 * Loads four ONNX models (duration predictor, text encoder, vector estimator,
 * vocoder) plus JSON config and a unicode indexer. Synthesis normalizes input
 * text, splits it into chunks, runs diffusion over latent audio, and decodes
 * to PCM via the vocoder. */

#define _POSIX_C_SOURCE 200809L

#include "tts_engine.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <onnxruntime_c_api.h>
#include <sndfile.h>
#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>
#include <unicode/utf8.h>
#include <yyjson.h>

/* Engine state: ONNX runtime handles, model sessions, and derived constants. */
struct JairisTtsEngine {
    const OrtApi *ort;
    OrtEnv *env;
    OrtSessionOptions *session_options;
    OrtAllocator *allocator;
    OrtMemoryInfo *cpu_memory_info;

    /* One ONNX session per pipeline stage. */
    OrtSession *duration_session;
    OrtSession *text_session;
    OrtSession *vector_session;
    OrtSession *vocoder_session;

    /* Cached output tensor names queried from each session at load time. */
    char *duration_output_name;
    char *text_output_name;
    char *vector_output_name;
    char *vocoder_output_name;

    char *model_dir;
    int sample_rate;
    int base_chunk_size;
    int ttl_chunk_compress_factor;
    int ttl_latent_dim;
    int latent_dim;              /* ttl_latent_dim * chunk_compress_factor */
    int latent_chunk_samples;    /* base_chunk_size * chunk_compress_factor */

    /* Maps Unicode code point -> model token id; indexed by code point. */
    int *unicode_indexer;
    size_t unicode_indexer_len;
};

/* Growable UTF-8 string builder used during text normalization. */
typedef struct ByteBuffer {
    char *data;
    size_t len;
    size_t cap;
} ByteBuffer;

/* Growable float array used to concatenate chunk audio. */
typedef struct FloatBuffer {
    float *data;
    size_t len;
    size_t cap;
} FloatBuffer;

/* Token ids and attention mask tensors fed into the ONNX text models. */
typedef struct TextTensors {
    int64_t *text_ids;
    float *text_mask;
    int64_t text_ids_dims[2];
    int64_t text_mask_dims[3];
    size_t text_len;
} TextTensors;

/* xorshift128+ style PRNG with Box-Muller spare for Gaussian noise. */
typedef struct Rng64 {
    uint64_t state;
    int has_spare;
    float spare;
} Rng64;

/* Write a formatted error message into the caller-provided buffer. */
static void set_error(char *error, size_t error_len, const char *fmt, ...) {
    if (!error || error_len == 0) {
        return;
    }

    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_len, fmt, ap);
    va_end(ap);
}

/* Heap-allocate a copy of a C string. */
static char *dup_cstr(const char *value) {
    if (!value) {
        return NULL;
    }
    size_t len = strlen(value);
    char *copy = (char *)malloc(len + 1);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, value, len + 1);
    return copy;
}

/* Copy a substring after trimming ASCII whitespace from both ends. */
static char *dup_range_trim_ascii(const char *value, size_t start, size_t end) {
    while (start < end && (value[start] == ' ' || value[start] == '\t' ||
                           value[start] == '\n' || value[start] == '\r')) {
        start++;
    }
    while (end > start && (value[end - 1] == ' ' || value[end - 1] == '\t' ||
                           value[end - 1] == '\n' || value[end - 1] == '\r')) {
        end--;
    }

    char *copy = (char *)malloc(end - start + 1);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, value + start, end - start);
    copy[end - start] = '\0';
    return copy;
}

/* Join directory and filename with a single '/' separator. */
static char *path_join(const char *dir, const char *file) {
    size_t dir_len = strlen(dir);
    size_t file_len = strlen(file);
    int need_slash = dir_len > 0 && dir[dir_len - 1] != '/';
    char *path = (char *)malloc(dir_len + (size_t)need_slash + file_len + 1);
    if (!path) {
        return NULL;
    }
    memcpy(path, dir, dir_len);
    size_t pos = dir_len;
    if (need_slash) {
        path[pos++] = '/';
    }
    memcpy(path + pos, file, file_len);
    path[pos + file_len] = '\0';
    return path;
}

/* Return 1 if the path exists and can be opened for reading. */
static int file_readable(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        return 0;
    }
    fclose(file);
    return 1;
}

/* Fail with an error if the required file is missing or unreadable. */
static int require_file(const char *path, char *error, size_t error_len) {
    if (!file_readable(path)) {
        set_error(error, error_len, "required file is missing or unreadable: %s", path);
        return -1;
    }
    return 0;
}

/* Convert an ONNX Runtime status into our error buffer; release on failure. */
static int ort_status_ok(const OrtApi *ort, OrtStatus *status, char *error, size_t error_len) {
    if (!status) {
        return 0;
    }

    const char *message = ort->GetErrorMessage(status);
    set_error(error, error_len, "ONNX Runtime error: %s", message ? message : "unknown error");
    ort->ReleaseStatus(status);
    return -1;
}

/* Release an OrtValue handle and null the caller's pointer. */
static void release_ort_value(const OrtApi *ort, OrtValue **value) {
    if (value && *value) {
        ort->ReleaseValue(*value);
        *value = NULL;
    }
}

/* Free a tensor name string allocated by the ONNX allocator. */
static void free_ort_name(JairisTtsEngine *engine, char **name) {
    if (engine && engine->allocator && name && *name) {
        engine->allocator->Free(engine->allocator, *name);
        *name = NULL;
    }
}

/* Query the first output tensor name from an ONNX session. */
static int load_first_output_name(
    JairisTtsEngine *engine,
    OrtSession *session,
    const char *label,
    char **out_name,
    char *error,
    size_t error_len) {
    size_t output_count = 0;
    if (ort_status_ok(engine->ort, engine->ort->SessionGetOutputCount(session, &output_count), error, error_len) != 0) {
        return -1;
    }
    if (output_count == 0) {
        set_error(error, error_len, "%s model has no outputs", label);
        return -1;
    }

    char *name = NULL;
    if (ort_status_ok(engine->ort, engine->ort->SessionGetOutputName(session, 0, engine->allocator, &name), error, error_len) != 0) {
        return -1;
    }
    *out_name = name;
    return 0;
}

/* Read a required integer field from a yyjson object. */
static int yyjson_get_int_required(
    yyjson_val *obj,
    const char *field,
    int *out_value,
    char *error,
    size_t error_len) {
    yyjson_val *value = yyjson_obj_get(obj, field);
    if (!value || !yyjson_is_int(value)) {
        set_error(error, error_len, "tts.json field is missing or not an integer: %s", field);
        return -1;
    }
    *out_value = (int)yyjson_get_sint(value);
    return 0;
}

/* Parse tts.json and derive sample rate, chunk sizes, and latent dimensions. */
static int load_tts_constants(JairisTtsEngine *engine, const char *tts_json_path, char *error, size_t error_len) {
    yyjson_read_err read_error;
    yyjson_doc *doc = yyjson_read_file(tts_json_path, 0, NULL, &read_error);
    if (!doc) {
        set_error(error, error_len, "failed to read %s: %s at byte %zu", tts_json_path, read_error.msg, read_error.pos);
        return -1;
    }

    int ok = -1;
    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_val *ae = yyjson_obj_get(root, "ae");
    yyjson_val *ttl = yyjson_obj_get(root, "ttl");
    if (!yyjson_is_obj(ae) || !yyjson_is_obj(ttl)) {
        set_error(error, error_len, "tts.json is missing required ae or ttl objects");
        goto done;
    }

    if (yyjson_get_int_required(ae, "sample_rate", &engine->sample_rate, error, error_len) != 0 ||
        yyjson_get_int_required(ae, "base_chunk_size", &engine->base_chunk_size, error, error_len) != 0 ||
        yyjson_get_int_required(ttl, "latent_dim", &engine->ttl_latent_dim, error, error_len) != 0 ||
        yyjson_get_int_required(ttl, "chunk_compress_factor", &engine->ttl_chunk_compress_factor, error, error_len) != 0) {
        goto done;
    }

    engine->latent_dim = engine->ttl_latent_dim * engine->ttl_chunk_compress_factor;
    engine->latent_chunk_samples = engine->base_chunk_size * engine->ttl_chunk_compress_factor;
    /* Reject zero or negative values that would break tensor sizing. */
    if (engine->sample_rate <= 0 || engine->base_chunk_size <= 0 ||
        engine->latent_dim <= 0 || engine->latent_chunk_samples <= 0) {
        set_error(error, error_len, "tts.json contains invalid runtime constants");
        goto done;
    }

    ok = 0;

done:
    yyjson_doc_free(doc);
    return ok;
}

/* Load unicode_indexer.json: array indexed by code point -> token id. */
static int load_unicode_indexer(JairisTtsEngine *engine, const char *path, char *error, size_t error_len) {
    yyjson_read_err read_error;
    yyjson_doc *doc = yyjson_read_file(path, 0, NULL, &read_error);
    if (!doc) {
        set_error(error, error_len, "failed to read %s: %s at byte %zu", path, read_error.msg, read_error.pos);
        return -1;
    }

    int ok = -1;
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_arr(root)) {
        set_error(error, error_len, "unicode_indexer.json must be a top-level integer array");
        goto done;
    }

    size_t count = yyjson_arr_size(root);
    int *indexer = (int *)malloc(count * sizeof(int));
    if (!indexer) {
        set_error(error, error_len, "out of memory loading unicode indexer");
        goto done;
    }

    size_t idx = 0;
    size_t max = 0;
    yyjson_val *entry = NULL;
    yyjson_arr_foreach(root, idx, max, entry) {
        if (!yyjson_is_int(entry)) {
            free(indexer);
            set_error(error, error_len, "unicode_indexer.json entry %zu is not an integer", idx);
            goto done;
        }
        indexer[idx] = (int)yyjson_get_sint(entry);
    }

    engine->unicode_indexer = indexer;
    engine->unicode_indexer_len = count;
    ok = 0;

done:
    yyjson_doc_free(doc);
    return ok;
}

/* Load one ONNX model file and cache its primary output tensor name. */
static int create_session(
    JairisTtsEngine *engine,
    const char *model_path,
    const char *label,
    OrtSession **out_session,
    char **out_output_name,
    char *error,
    size_t error_len) {
    if (require_file(model_path, error, error_len) != 0) {
        return -1;
    }

    if (ort_status_ok(engine->ort,
                      engine->ort->CreateSession(engine->env, model_path, engine->session_options, out_session),
                      error,
                      error_len) != 0) {
        return -1;
    }

    return load_first_output_name(engine, *out_session, label, out_output_name, error, error_len);
}

/* Fill config with library defaults (model dir, thread counts). */
void jairis_tts_engine_config_defaults(JairisTtsEngineConfig *config) {
    if (!config) {
        return;
    }
    config->model_dir = JAIRIS_TTS_DEFAULT_MODEL_DIR;
    config->intra_op_num_threads = 0;
    config->inter_op_num_threads = 0;
}

/* Fill synthesis options with defaults (lang, steps, speed, seed). */
void jairis_tts_synthesize_options_defaults(JairisTtsSynthesizeOptions *options) {
    if (!options) {
        return;
    }
    options->text = NULL;
    options->lang = JAIRIS_TTS_DEFAULT_LANG;
    options->total_step = JAIRIS_TTS_DEFAULT_TOTAL_STEP;
    options->speed = JAIRIS_TTS_DEFAULT_SPEED;
    options->deterministic = 0;
    options->seed = 0;
}

/* Create and initialize the TTS engine: ONNX env, models, and JSON config. */
int jairis_tts_engine_create(
    const JairisTtsEngineConfig *config,
    JairisTtsEngine **out_engine,
    char *error,
    size_t error_len) {
    if (!out_engine) {
        set_error(error, error_len, "out_engine is required");
        return -1;
    }
    *out_engine = NULL;

    JairisTtsEngineConfig defaults;
    jairis_tts_engine_config_defaults(&defaults);
    if (!config) {
        config = &defaults;
    }

    const char *model_dir = config->model_dir ? config->model_dir : JAIRIS_TTS_DEFAULT_MODEL_DIR;
    JairisTtsEngine *engine = (JairisTtsEngine *)calloc(1, sizeof(*engine));
    if (!engine) {
        set_error(error, error_len, "out of memory creating engine");
        return -1;
    }

    engine->model_dir = dup_cstr(model_dir);
    if (!engine->model_dir) {
        set_error(error, error_len, "out of memory copying model dir");
        jairis_tts_engine_free(engine);
        return -1;
    }

    engine->ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!engine->ort) {
        set_error(error, error_len, "failed to load ONNX Runtime C API");
        jairis_tts_engine_free(engine);
        return -1;
    }

    /* Bootstrap ONNX Runtime: env, session options, CPU memory, allocator. */
    if (ort_status_ok(engine->ort,
                      engine->ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "jairis_tts", &engine->env),
                      error,
                      error_len) != 0 ||
        ort_status_ok(engine->ort, engine->ort->CreateSessionOptions(&engine->session_options), error, error_len) != 0 ||
        ort_status_ok(engine->ort,
                      engine->ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &engine->cpu_memory_info),
                      error,
                      error_len) != 0 ||
        ort_status_ok(engine->ort, engine->ort->GetAllocatorWithDefaultOptions(&engine->allocator), error, error_len) != 0) {
        jairis_tts_engine_free(engine);
        return -1;
    }

    /* Optional thread tuning for ONNX intra/inter-op parallelism. */
    if (config->intra_op_num_threads > 0 &&
        ort_status_ok(engine->ort,
                      engine->ort->SetIntraOpNumThreads(engine->session_options, config->intra_op_num_threads),
                      error,
                      error_len) != 0) {
        jairis_tts_engine_free(engine);
        return -1;
    }
    if (config->inter_op_num_threads > 0 &&
        ort_status_ok(engine->ort,
                      engine->ort->SetInterOpNumThreads(engine->session_options, config->inter_op_num_threads),
                      error,
                      error_len) != 0) {
        jairis_tts_engine_free(engine);
        return -1;
    }

    char *tts_json_path = path_join(model_dir, "tts.json");
    char *unicode_path = path_join(model_dir, "unicode_indexer.json");
    char *duration_path = path_join(model_dir, "duration_predictor.onnx");
    char *text_path = path_join(model_dir, "text_encoder.onnx");
    char *vector_path = path_join(model_dir, "vector_estimator.onnx");
    char *vocoder_path = path_join(model_dir, "vocoder.onnx");
    /* All model assets live under model_dir with fixed filenames. */
    if (!tts_json_path || !unicode_path || !duration_path || !text_path || !vector_path || !vocoder_path) {
        set_error(error, error_len, "out of memory building model paths");
        free(tts_json_path);
        free(unicode_path);
        free(duration_path);
        free(text_path);
        free(vector_path);
        free(vocoder_path);
        jairis_tts_engine_free(engine);
        return -1;
    }

    /* Load config, indexer, and all four ONNX pipeline models. */
    int ok =
        require_file(tts_json_path, error, error_len) == 0 &&
        require_file(unicode_path, error, error_len) == 0 &&
        load_tts_constants(engine, tts_json_path, error, error_len) == 0 &&
        load_unicode_indexer(engine, unicode_path, error, error_len) == 0 &&
        create_session(engine, duration_path, "duration_predictor", &engine->duration_session, &engine->duration_output_name, error, error_len) == 0 &&
        create_session(engine, text_path, "text_encoder", &engine->text_session, &engine->text_output_name, error, error_len) == 0 &&
        create_session(engine, vector_path, "vector_estimator", &engine->vector_session, &engine->vector_output_name, error, error_len) == 0 &&
        create_session(engine, vocoder_path, "vocoder", &engine->vocoder_session, &engine->vocoder_output_name, error, error_len) == 0;

    free(tts_json_path);
    free(unicode_path);
    free(duration_path);
    free(text_path);
    free(vector_path);
    free(vocoder_path);

    if (!ok) {
        jairis_tts_engine_free(engine);
        return -1;
    }

    *out_engine = engine;
    return 0;
}

/* Release all ONNX resources, model paths, and heap allocations. */
void jairis_tts_engine_free(JairisTtsEngine *engine) {
    if (!engine) {
        return;
    }

    if (engine->ort) {
        free_ort_name(engine, &engine->duration_output_name);
        free_ort_name(engine, &engine->text_output_name);
        free_ort_name(engine, &engine->vector_output_name);
        free_ort_name(engine, &engine->vocoder_output_name);

        if (engine->duration_session) {
            engine->ort->ReleaseSession(engine->duration_session);
        }
        if (engine->text_session) {
            engine->ort->ReleaseSession(engine->text_session);
        }
        if (engine->vector_session) {
            engine->ort->ReleaseSession(engine->vector_session);
        }
        if (engine->vocoder_session) {
            engine->ort->ReleaseSession(engine->vocoder_session);
        }
        if (engine->cpu_memory_info) {
            engine->ort->ReleaseMemoryInfo(engine->cpu_memory_info);
        }
        if (engine->session_options) {
            engine->ort->ReleaseSessionOptions(engine->session_options);
        }
        if (engine->env) {
            engine->ort->ReleaseEnv(engine->env);
        }
    }

    free(engine->model_dir);
    free(engine->unicode_indexer);
    free(engine);
}

/* Parse a 3-element integer dims array from a style JSON tensor object. */
static int parse_dims3(yyjson_val *tensor, const char *field_name, int64_t dims[3], char *error, size_t error_len) {
    yyjson_val *dims_value = yyjson_obj_get(tensor, "dims");
    if (!yyjson_is_arr(dims_value) || yyjson_arr_size(dims_value) != 3) {
        set_error(error, error_len, "%s.dims must be an array of 3 integers", field_name);
        return -1;
    }

    size_t idx = 0;
    size_t max = 0;
    yyjson_val *entry = NULL;
    yyjson_arr_foreach(dims_value, idx, max, entry) {
        if (!yyjson_is_int(entry)) {
            set_error(error, error_len, "%s.dims[%zu] is not an integer", field_name, idx);
            return -1;
        }
        dims[idx] = yyjson_get_sint(entry);
    }
    return 0;
}

/* Recursively flatten nested JSON number arrays into a contiguous float buffer. */
static int flatten_float_array(
    yyjson_val *value,
    float *out,
    size_t expected,
    size_t *offset,
    const char *field_name,
    char *error,
    size_t error_len) {
    if (yyjson_is_arr(value)) {
        size_t idx = 0;
        size_t max = 0;
        yyjson_val *child = NULL;
        yyjson_arr_foreach(value, idx, max, child) {
            if (flatten_float_array(child, out, expected, offset, field_name, error, error_len) != 0) {
                return -1;
            }
        }
        return 0;
    }

    if (!yyjson_is_num(value)) {
        set_error(error, error_len, "%s.data contains a non-numeric value", field_name);
        return -1;
    }
    if (*offset >= expected) {
        set_error(error, error_len, "%s.data contains more values than its dims declare", field_name);
        return -1;
    }
    out[*offset] = (float)yyjson_get_real(value);
    (*offset)++;
    return 0;
}

/* Load one float32 style tensor (dims + data) from a voice style JSON file. */
static int load_style_tensor(
    yyjson_val *root,
    const char *field_name,
    const int64_t expected_dims[3],
    float **out_data,
    int64_t out_dims[3],
    size_t *out_count,
    char *error,
    size_t error_len) {
    yyjson_val *tensor = yyjson_obj_get(root, field_name);
    if (!yyjson_is_obj(tensor)) {
        set_error(error, error_len, "style JSON is missing object: %s", field_name);
        return -1;
    }

    yyjson_val *type = yyjson_obj_get(tensor, "type");
    if (type && yyjson_is_str(type) && strcmp(yyjson_get_str(type), "float32") != 0) {
        set_error(error, error_len, "%s.type must be float32", field_name);
        return -1;
    }

    if (parse_dims3(tensor, field_name, out_dims, error, error_len) != 0) {
        return -1;
    }
    for (int i = 0; i < 3; i++) {
        if (out_dims[i] != expected_dims[i]) {
            set_error(error,
                      error_len,
                      "%s.dims must be [%lld,%lld,%lld], got [%lld,%lld,%lld]",
                      field_name,
                      (long long)expected_dims[0],
                      (long long)expected_dims[1],
                      (long long)expected_dims[2],
                      (long long)out_dims[0],
                      (long long)out_dims[1],
                      (long long)out_dims[2]);
            return -1;
        }
    }

    size_t count = (size_t)(out_dims[0] * out_dims[1] * out_dims[2]);
    float *data = (float *)malloc(count * sizeof(float));
    if (!data) {
        set_error(error, error_len, "out of memory loading %s", field_name);
        return -1;
    }

    yyjson_val *data_value = yyjson_obj_get(tensor, "data");
    size_t offset = 0;
    if (!data_value || flatten_float_array(data_value, data, count, &offset, field_name, error, error_len) != 0) {
        free(data);
        return -1;
    }
    if (offset != count) {
        free(data);
        set_error(error, error_len, "%s.data contains %zu values, expected %zu", field_name, offset, count);
        return -1;
    }

    *out_data = data;
    *out_count = count;
    return 0;
}

/* Derive a voice display name from the style file basename (strip .json). */
static char *voice_name_from_path(const char *path) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    char *name = dup_cstr(base);
    if (!name) {
        return NULL;
    }

    char *dot = strrchr(name, '.');
    if (dot && strcmp(dot, ".json") == 0) {
        *dot = '\0';
    }
    return name;
}

/* Load style_ttl and style_dp tensors from a voice style JSON file. */
int jairis_tts_style_load(
    const char *style_path,
    JairisTtsStyle *out_style,
    char *error,
    size_t error_len) {
    if (!style_path || !out_style) {
        set_error(error, error_len, "style_path and out_style are required");
        return -1;
    }
    memset(out_style, 0, sizeof(*out_style));

    if (require_file(style_path, error, error_len) != 0) {
        return -1;
    }

    yyjson_read_err read_error;
    yyjson_doc *doc = yyjson_read_file(style_path, 0, NULL, &read_error);
    if (!doc) {
        set_error(error, error_len, "failed to read %s: %s at byte %zu", style_path, read_error.msg, read_error.pos);
        return -1;
    }

    /* Fixed tensor shapes expected by the duration and text encoders. */
    const int64_t ttl_dims[3] = {1, 50, 256};
    const int64_t dp_dims[3] = {1, 8, 16};
    int ok = -1;
    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!yyjson_is_obj(root)) {
        set_error(error, error_len, "style JSON root must be an object");
        goto done;
    }

    if (load_style_tensor(root, "style_ttl", ttl_dims, &out_style->ttl, out_style->ttl_dims, &out_style->ttl_count, error, error_len) != 0 ||
        load_style_tensor(root, "style_dp", dp_dims, &out_style->dp, out_style->dp_dims, &out_style->dp_count, error, error_len) != 0) {
        goto done;
    }

    out_style->path = dup_cstr(style_path);
    out_style->voice_name = voice_name_from_path(style_path);
    if (!out_style->path || !out_style->voice_name) {
        set_error(error, error_len, "out of memory copying style metadata");
        goto done;
    }

    ok = 0;

done:
    yyjson_doc_free(doc);
    if (ok != 0) {
        jairis_tts_style_free(out_style);
    }
    return ok;
}

/* Free heap memory owned by a loaded style object. */
void jairis_tts_style_free(JairisTtsStyle *style) {
    if (!style) {
        return;
    }
    free(style->ttl);
    free(style->dp);
    free(style->path);
    free(style->voice_name);
    memset(style, 0, sizeof(*style));
}

/* Return the voice name from style metadata, or "voice" if unset. */
const char *jairis_tts_style_voice_name(const JairisTtsStyle *style) {
    return style && style->voice_name ? style->voice_name : "voice";
}

/* Ensure the byte buffer has room for extra bytes plus a trailing NUL. */
static int byte_buffer_reserve(ByteBuffer *buffer, size_t extra) {
    if (buffer->len + extra + 1 <= buffer->cap) {
        return 0;
    }

    size_t new_cap = buffer->cap ? buffer->cap : 128;
    while (new_cap < buffer->len + extra + 1) {
        new_cap *= 2;
    }
    char *next = (char *)realloc(buffer->data, new_cap);
    if (!next) {
        return -1;
    }
    buffer->data = next;
    buffer->cap = new_cap;
    return 0;
}

/* Append raw bytes to a byte buffer, growing as needed. */
static int byte_buffer_append(ByteBuffer *buffer, const char *data, size_t len) {
    if (byte_buffer_reserve(buffer, len) != 0) {
        return -1;
    }
    memcpy(buffer->data + buffer->len, data, len);
    buffer->len += len;
    buffer->data[buffer->len] = '\0';
    return 0;
}

/* Append a NUL-terminated C string to a byte buffer. */
static int byte_buffer_append_cstr(ByteBuffer *buffer, const char *value) {
    return byte_buffer_append(buffer, value, strlen(value));
}

/* UTF-8-encode one Unicode code point and append it to the buffer. */
static int byte_buffer_append_cp(ByteBuffer *buffer, UChar32 cp) {
    char tmp[U8_MAX_LENGTH];
    int32_t offset = 0;
    UBool failure = 0;
    U8_APPEND(tmp, offset, (int32_t)sizeof(tmp), cp, failure);
    if (failure) {
        return -1;
    }
    return byte_buffer_append(buffer, tmp, (size_t)offset);
}

/* Release byte buffer heap storage and reset the struct. */
static void byte_buffer_free(ByteBuffer *buffer) {
    if (!buffer) {
        return;
    }
    free(buffer->data);
    memset(buffer, 0, sizeof(*buffer));
}

/* Append a run of float samples to a growable float buffer. */
static int float_buffer_append(FloatBuffer *buffer, const float *data, size_t count) {
    if (count == 0) {
        return 0;
    }
    if (buffer->len + count > buffer->cap) {
        size_t new_cap = buffer->cap ? buffer->cap : 4096;
        while (new_cap < buffer->len + count) {
            new_cap *= 2;
        }
        float *next = (float *)realloc(buffer->data, new_cap * sizeof(float));
        if (!next) {
            return -1;
        }
        buffer->data = next;
        buffer->cap = new_cap;
    }
    memcpy(buffer->data + buffer->len, data, count * sizeof(float));
    buffer->len += count;
    return 0;
}

/* Append zero-filled samples (used for inter-chunk silence). */
static int float_buffer_append_zeros(FloatBuffer *buffer, size_t count) {
    if (count == 0) {
        return 0;
    }
    if (buffer->len + count > buffer->cap) {
        size_t new_cap = buffer->cap ? buffer->cap : 4096;
        while (new_cap < buffer->len + count) {
            new_cap *= 2;
        }
        float *next = (float *)realloc(buffer->data, new_cap * sizeof(float));
        if (!next) {
            return -1;
        }
        buffer->data = next;
        buffer->cap = new_cap;
    }
    memset(buffer->data + buffer->len, 0, count * sizeof(float));
    buffer->len += count;
    return 0;
}

/* Return 1 if lang is in the model's supported ISO 639-1 language list. */
static int is_supported_lang(const char *lang) {
    static const char *const langs[] = {
        "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi",
        "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
        "ru", "sk", "sl", "sv", "tr", "uk", "vi",
    };
    if (!lang) {
        return 0;
    }
    for (size_t i = 0; i < sizeof(langs) / sizeof(langs[0]); i++) {
        if (strcmp(lang, langs[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

/* Return 1 for emoji and decorative symbols stripped during normalization. */
static int is_removed_symbol(UChar32 cp) {
    return (cp >= 0x1F000 && cp <= 0x1FAFF) ||
           (cp >= 0x2600 && cp <= 0x27BF) ||
           (cp >= 0xFE00 && cp <= 0xFE0F) ||
           cp == 0x200D;
}

/* Append one normalized code point: strip symbols, fold whitespace, map punctuation. */
static int append_normalized_cp(ByteBuffer *buffer, UChar32 cp, int *last_was_space) {
    if (is_removed_symbol(cp)) {
        return 0;
    }

    /* Collapse any whitespace run into a single ASCII space. */
    if (u_isUWhiteSpace(cp) || cp == 0x00A0 || cp == 0x3000) {
        if (!*last_was_space && buffer->len > 0) {
            if (byte_buffer_append(buffer, " ", 1) != 0) {
                return -1;
            }
            *last_was_space = 1;
        }
        return 0;
    }

    *last_was_space = 0;
    /* Map typographic and fullwidth punctuation to ASCII equivalents. */
    switch (cp) {
        case 0x2018:
        case 0x2019:
        case 0x201A:
        case 0x201B:
            return byte_buffer_append(buffer, "'", 1);
        case 0x201C:
        case 0x201D:
        case 0x201E:
        case 0x201F:
            return byte_buffer_append(buffer, "\"", 1);
        case 0x2013:
        case 0x2014:
        case 0x2212:
            return byte_buffer_append(buffer, "-", 1);
        case 0x2026:
            return byte_buffer_append(buffer, "...", 3);
        case 0xFF01:
            return byte_buffer_append(buffer, "!", 1);
        case 0xFF08:
            return byte_buffer_append(buffer, "(", 1);
        case 0xFF09:
            return byte_buffer_append(buffer, ")", 1);
        case 0xFF0C:
            return byte_buffer_append(buffer, ",", 1);
        case 0xFF0E:
            return byte_buffer_append(buffer, ".", 1);
        case 0xFF1A:
            return byte_buffer_append(buffer, ":", 1);
        case 0xFF1B:
            return byte_buffer_append(buffer, ";", 1);
        case 0xFF1F:
            return byte_buffer_append(buffer, "?", 1);
        default:
            return byte_buffer_append_cp(buffer, cp);
    }
}

/* Convert UTF-8 text to a newly allocated UTF-16 (UChar) buffer. */
static int utf8_to_utf16(const char *text, UChar **out, int32_t *out_len, char *error, size_t error_len) {
    UErrorCode status = U_ZERO_ERROR;
    int32_t needed = 0;
    u_strFromUTF8(NULL, 0, &needed, text, -1, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        set_error(error, error_len, "invalid UTF-8 input text");
        return -1;
    }

    status = U_ZERO_ERROR;
    UChar *buffer = (UChar *)malloc((size_t)(needed + 1) * sizeof(UChar));
    if (!buffer) {
        set_error(error, error_len, "out of memory converting text");
        return -1;
    }
    u_strFromUTF8(buffer, needed + 1, out_len, text, -1, &status);
    if (U_FAILURE(status)) {
        free(buffer);
        set_error(error, error_len, "failed to convert text from UTF-8");
        return -1;
    }

    *out = buffer;
    return 0;
}

/* NFKD-normalize text, strip symbols, and collapse whitespace to UTF-8. */
static int normalize_text_body(const char *text, char **out_text, char *error, size_t error_len) {
    UChar *input = NULL;
    int32_t input_len = 0;
    if (utf8_to_utf16(text, &input, &input_len, error, error_len) != 0) {
        return -1;
    }

    UErrorCode status = U_ZERO_ERROR;
    const UNormalizer2 *nfkd = unorm2_getNFKDInstance(&status);
    if (U_FAILURE(status)) {
        free(input);
        set_error(error, error_len, "failed to initialize ICU NFKD normalizer");
        return -1;
    }

    status = U_ZERO_ERROR;
    int32_t needed = unorm2_normalize(nfkd, input, input_len, NULL, 0, &status);
    if (status != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(status)) {
        free(input);
        set_error(error, error_len, "failed to size normalized text");
        return -1;
    }

    status = U_ZERO_ERROR;
    UChar *normalized = (UChar *)malloc((size_t)(needed + 1) * sizeof(UChar));
    if (!normalized) {
        free(input);
        set_error(error, error_len, "out of memory normalizing text");
        return -1;
    }
    int32_t norm_len = unorm2_normalize(nfkd, input, input_len, normalized, needed + 1, &status);
    free(input);
    if (U_FAILURE(status)) {
        free(normalized);
        set_error(error, error_len, "failed to normalize text");
        return -1;
    }

    ByteBuffer body = {0};
    int last_was_space = 0;
    for (int32_t i = 0; i < norm_len;) {
        UChar32 cp = 0;
        U16_NEXT(normalized, i, norm_len, cp);
        if (cp < 0) {
            byte_buffer_free(&body);
            free(normalized);
            set_error(error, error_len, "invalid Unicode scalar in normalized text");
            return -1;
        }
        if (append_normalized_cp(&body, cp, &last_was_space) != 0) {
            byte_buffer_free(&body);
            free(normalized);
            set_error(error, error_len, "out of memory building normalized text");
            return -1;
        }
    }
    free(normalized);

    /* Drop trailing spaces left over from whitespace collapsing. */
    while (body.len > 0 && body.data[body.len - 1] == ' ') {
        body.data[--body.len] = '\0';
    }
    if (body.len == 0) {
        byte_buffer_free(&body);
        set_error(error, error_len, "text must not be empty");
        return -1;
    }

    *out_text = body.data;
    return 0;
}

/* Return 1 if text already ends with sentence-ending punctuation. */
static int ends_with_sentence_punctuation(const char *text) {
    int32_t len = (int32_t)strlen(text);
    if (len <= 0) {
        return 0;
    }

    int32_t offset = len;
    UChar32 cp = 0;
    U8_PREV(text, 0, offset, cp);
    return cp == '.' || cp == '!' || cp == '?' || cp == ';' || cp == ':' ||
           cp == 0x3002 || cp == 0xFF01 || cp == 0xFF1F;
}

/* Wrap normalized text in <lang>...</lang> tags; add '.' if no closing punct. */
static int normalize_and_wrap_text(const char *text, const char *lang, char **out_text, char *error, size_t error_len) {
    char *body = NULL;
    if (normalize_text_body(text, &body, error, error_len) != 0) {
        return -1;
    }

    ByteBuffer wrapped = {0};
    if (byte_buffer_append(&wrapped, "<", 1) != 0 ||
        byte_buffer_append_cstr(&wrapped, lang) != 0 ||
        byte_buffer_append(&wrapped, ">", 1) != 0 ||
        byte_buffer_append_cstr(&wrapped, body) != 0 ||
        (!ends_with_sentence_punctuation(body) && byte_buffer_append(&wrapped, ".", 1) != 0) ||
        byte_buffer_append(&wrapped, "</", 2) != 0 ||
        byte_buffer_append_cstr(&wrapped, lang) != 0 ||
        byte_buffer_append(&wrapped, ">", 1) != 0) {
        free(body);
        byte_buffer_free(&wrapped);
        set_error(error, error_len, "out of memory building tagged text");
        return -1;
    }

    free(body);
    *out_text = wrapped.data;
    return 0;
}

/* UTF-8-encode a code point for human-readable error messages. */
static int encode_cp_for_error(UChar32 cp, char out[16]) {
    UChar chars[2];
    int32_t chars_len = 0;
    UBool failure = 0;
    U16_APPEND(chars, chars_len, 2, cp, failure);
    if (failure) {
        snprintf(out, 16, "U+%04X", (unsigned)cp);
        return -1;
    }

    UErrorCode status = U_ZERO_ERROR;
    int32_t out_len = 0;
    u_strToUTF8(out, 16, &out_len, chars, chars_len, &status);
    if (U_FAILURE(status)) {
        snprintf(out, 16, "U+%04X", (unsigned)cp);
        return -1;
    }
    out[out_len] = '\0';
    return 0;
}

/* Build text_ids and text_mask tensors for one synthesis chunk. */
static int prepare_text_tensors(
    const JairisTtsEngine *engine,
    const char *chunk,
    const char *lang,
    TextTensors *out,
    char *error,
    size_t error_len) {
    memset(out, 0, sizeof(*out));

    char *tagged = NULL;
    if (normalize_and_wrap_text(chunk, lang, &tagged, error, error_len) != 0) {
        return -1;
    }

    /* Count code points after normalization and language tagging. */
    size_t cp_count = 0;
    int32_t len = (int32_t)strlen(tagged);
    for (int32_t i = 0; i < len;) {
        UChar32 cp = 0;
        U8_NEXT(tagged, i, len, cp);
        if (cp < 0) {
            free(tagged);
            set_error(error, error_len, "invalid UTF-8 after text normalization");
            return -1;
        }
        cp_count++;
    }

    int64_t *ids = (int64_t *)malloc(cp_count * sizeof(int64_t));
    float *mask = (float *)malloc(cp_count * sizeof(float));
    if (!ids || !mask) {
        free(tagged);
        free(ids);
        free(mask);
        set_error(error, error_len, "out of memory preparing text tensors");
        return -1;
    }

    size_t idx = 0;
    for (int32_t i = 0; i < len;) {
        UChar32 cp = 0;
        U8_NEXT(tagged, i, len, cp);
        if (cp < 0 || (uint32_t)cp >= engine->unicode_indexer_len || engine->unicode_indexer[cp] < 0) {
            /* Character is outside the model vocabulary for this language. */
            char offending[16];
            encode_cp_for_error(cp, offending);
            free(tagged);
            free(ids);
            free(mask);
            set_error(error, error_len, "unsupported character for language %s: '%s' (U+%04X)", lang, offending, (unsigned)cp);
            return -1;
        }
        ids[idx] = engine->unicode_indexer[cp];
        mask[idx] = 1.0f;
        idx++;
    }
    free(tagged);

    out->text_ids = ids;
    out->text_mask = mask;
    out->text_len = cp_count;
    out->text_ids_dims[0] = 1;
    out->text_ids_dims[1] = (int64_t)cp_count;
    out->text_mask_dims[0] = 1;
    out->text_mask_dims[1] = 1;
    out->text_mask_dims[2] = (int64_t)cp_count;
    return 0;
}

/* Free heap arrays inside a TextTensors struct. */
static void text_tensors_free(TextTensors *tensors) {
    if (!tensors) {
        return;
    }
    free(tensors->text_ids);
    free(tensors->text_mask);
    memset(tensors, 0, sizeof(*tensors));
}

/* Advance the xorshift128+ state and return the next 64-bit value. */
static uint64_t rng_next_u64(Rng64 *rng) {
    uint64_t x = rng->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng->state = x;
    return x * UINT64_C(2685821657736338717);
}

/* Uniform float in (0, 1) for Box-Muller sampling. */
static float rng_uniform_open(Rng64 *rng) {
    uint64_t value = rng_next_u64(rng);
    double unit = ((value >> 11) + 1.0) * (1.0 / 9007199254740994.0);
    return (float)unit;
}

/* Standard normal sample via Box-Muller; caches one spare value per pair. */
static float rng_normal(Rng64 *rng) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->spare;
    }

    float u1 = rng_uniform_open(rng);
    float u2 = rng_uniform_open(rng);
    float radius = sqrtf(-2.0f * logf(u1));
    float theta = 6.2831853071795864769f * u2;
    rng->spare = radius * sinf(theta);
    rng->has_spare = 1;
    return radius * cosf(theta);
}

/* Get mutable float pointer and element count from an ONNX output tensor. */
static int tensor_float_data(
    const JairisTtsEngine *engine,
    OrtValue *value,
    float **out_data,
    size_t *out_count,
    char *error,
    size_t error_len) {
    OrtTensorTypeAndShapeInfo *shape = NULL;
    if (ort_status_ok(engine->ort, engine->ort->GetTensorTypeAndShape(value, &shape), error, error_len) != 0) {
        return -1;
    }

    size_t count = 0;
    int ok = ort_status_ok(engine->ort, engine->ort->GetTensorShapeElementCount(shape, &count), error, error_len);
    engine->ort->ReleaseTensorTypeAndShapeInfo(shape);
    if (ok != 0) {
        return -1;
    }

    float *data = NULL;
    if (ort_status_ok(engine->ort, engine->ort->GetTensorMutableData(value, (void **)&data), error, error_len) != 0) {
        return -1;
    }
    *out_data = data;
    *out_count = count;
    return 0;
}

/* Deep-copy ONNX float tensor output into a caller-owned buffer. */
static int copy_float_tensor(
    const JairisTtsEngine *engine,
    OrtValue *value,
    float **out_data,
    size_t *out_count,
    char *error,
    size_t error_len) {
    float *data = NULL;
    size_t count = 0;
    if (tensor_float_data(engine, value, &data, &count, error, error_len) != 0) {
        return -1;
    }

    float *copy = (float *)malloc(count * sizeof(float));
    if (!copy) {
        set_error(error, error_len, "out of memory copying tensor output");
        return -1;
    }
    memcpy(copy, data, count * sizeof(float));
    *out_data = copy;
    *out_count = count;
    return 0;
}

/* Wrap int64 data in an OrtValue tensor on CPU memory. */
static int make_tensor_int64(
    const JairisTtsEngine *engine,
    int64_t *data,
    size_t count,
    const int64_t *dims,
    size_t dim_count,
    OrtValue **out,
    char *error,
    size_t error_len) {
    return ort_status_ok(engine->ort,
                         engine->ort->CreateTensorWithDataAsOrtValue(engine->cpu_memory_info,
                                                                      data,
                                                                      count * sizeof(int64_t),
                                                                      dims,
                                                                      dim_count,
                                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                                      out),
                         error,
                         error_len);
}

/* Wrap float data in an OrtValue tensor on CPU memory. */
static int make_tensor_float(
    const JairisTtsEngine *engine,
    float *data,
    size_t count,
    const int64_t *dims,
    size_t dim_count,
    OrtValue **out,
    char *error,
    size_t error_len) {
    return ort_status_ok(engine->ort,
                         engine->ort->CreateTensorWithDataAsOrtValue(engine->cpu_memory_info,
                                                                      data,
                                                                      count * sizeof(float),
                                                                      dims,
                                                                      dim_count,
                                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                                      out),
                         error,
                         error_len);
}

/* Run the full ONNX pipeline for one text chunk and return PCM audio. */
static int infer_chunk(
    JairisTtsEngine *engine,
    const JairisTtsStyle *style,
    const char *chunk,
    const char *lang,
    int total_step,
    float speed,
    Rng64 *rng,
    JairisTtsAudio *out_audio,
    char *error,
    size_t error_len) {
    memset(out_audio, 0, sizeof(*out_audio));

    TextTensors text = {0};
    OrtValue *text_ids_value = NULL;
    OrtValue *text_mask_value = NULL;
    OrtValue *style_dp_value = NULL;
    OrtValue *style_ttl_value = NULL;
    OrtValue *duration_value = NULL;
    OrtValue *text_emb_value = NULL;
    OrtValue *latent_mask_value = NULL;
    OrtValue *total_step_value = NULL;
    OrtValue *current_step_value = NULL;
    OrtValue *xt_value = NULL;
    OrtValue *vocoder_value = NULL;
    float *noisy_latent = NULL;
    float *latent_mask = NULL;
    int ok = -1;

    if (prepare_text_tensors(engine, chunk, lang, &text, error, error_len) != 0) {
        goto done;
    }

    if (make_tensor_int64(engine, text.text_ids, text.text_len, text.text_ids_dims, 2, &text_ids_value, error, error_len) != 0 ||
        make_tensor_float(engine, text.text_mask, text.text_len, text.text_mask_dims, 3, &text_mask_value, error, error_len) != 0 ||
        make_tensor_float(engine, (float *)style->dp, style->dp_count, style->dp_dims, 3, &style_dp_value, error, error_len) != 0 ||
        make_tensor_float(engine, (float *)style->ttl, style->ttl_count, style->ttl_dims, 3, &style_ttl_value, error, error_len) != 0) {
        goto done;
    }

    const char *duration_inputs[] = {"text_ids", "style_dp", "text_mask"};
    const OrtValue *duration_values[] = {text_ids_value, style_dp_value, text_mask_value};
    const char *duration_outputs[] = {engine->duration_output_name};
    /* Stage 1: predict speech duration in model time units. */
    if (ort_status_ok(engine->ort,
                      engine->ort->Run(engine->duration_session,
                                       NULL,
                                       duration_inputs,
                                       duration_values,
                                       3,
                                       duration_outputs,
                                       1,
                                       &duration_value),
                      error,
                      error_len) != 0) {
        goto done;
    }

    float *duration_data = NULL;
    size_t duration_count = 0;
    if (tensor_float_data(engine, duration_value, &duration_data, &duration_count, error, error_len) != 0 || duration_count < 1) {
        if (duration_count < 1) {
            set_error(error, error_len, "duration predictor returned no duration values");
        }
        goto done;
    }
    float duration_seconds = duration_data[0] / speed;
    /* Higher speed shortens predicted duration (faster speech). */
    if (!(duration_seconds > 0.0f) || !isfinite(duration_seconds)) {
        set_error(error, error_len, "duration predictor returned invalid duration");
        goto done;
    }

    const char *text_inputs[] = {"text_ids", "style_ttl", "text_mask"};
    const OrtValue *text_values[] = {text_ids_value, style_ttl_value, text_mask_value};
    const char *text_outputs[] = {engine->text_output_name};
    /* Stage 2: encode text into embeddings used by the vector estimator. */
    if (ort_status_ok(engine->ort,
                      engine->ort->Run(engine->text_session,
                                       NULL,
                                       text_inputs,
                                       text_values,
                                       3,
                                       text_outputs,
                                       1,
                                       &text_emb_value),
                      error,
                      error_len) != 0) {
        goto done;
    }

    int64_t wav_len = (int64_t)(duration_seconds * (float)engine->sample_rate);
    int64_t latent_len = (int64_t)ceil((double)wav_len / (double)engine->latent_chunk_samples);
    if (latent_len < 1) {
        latent_len = 1;
    }

    int64_t latent_dims[3] = {1, engine->latent_dim, latent_len};
    int64_t latent_mask_dims[3] = {1, 1, latent_len};
    size_t latent_count = (size_t)latent_dims[0] * (size_t)latent_dims[1] * (size_t)latent_dims[2];
    noisy_latent = (float *)malloc(latent_count * sizeof(float));
    latent_mask = (float *)malloc((size_t)latent_len * sizeof(float));
    if (!noisy_latent || !latent_mask) {
        set_error(error, error_len, "out of memory creating latent tensors");
        goto done;
    }

    /* Mask marks which latent frames correspond to real audio vs padding. */
    int64_t active_latents = (int64_t)ceil((double)wav_len / (double)engine->latent_chunk_samples);
    if (active_latents < 1) {
        active_latents = 1;
    }
    for (int64_t i = 0; i < latent_len; i++) {
        latent_mask[i] = i < active_latents ? 1.0f : 0.0f;
    }
    /* Initialize diffusion state with masked Gaussian noise. */
    for (size_t i = 0; i < latent_count; i++) {
        int64_t latent_index = (int64_t)(i % (size_t)latent_len);
        noisy_latent[i] = rng_normal(rng) * latent_mask[latent_index];
    }

    if (make_tensor_float(engine, noisy_latent, latent_count, latent_dims, 3, &xt_value, error, error_len) != 0 ||
        make_tensor_float(engine, latent_mask, (size_t)latent_len, latent_mask_dims, 3, &latent_mask_value, error, error_len) != 0) {
        goto done;
    }

    float total_step_scalar[1] = {(float)total_step};
    int64_t scalar_dims[1] = {1};
    if (make_tensor_float(engine, total_step_scalar, 1, scalar_dims, 1, &total_step_value, error, error_len) != 0) {
        goto done;
    }

    for (int step = 0; step < total_step; step++) {
        float current_step_scalar[1] = {(float)step};
        if (make_tensor_float(engine, current_step_scalar, 1, scalar_dims, 1, &current_step_value, error, error_len) != 0) {
            goto done;
        }

        /* Stage 3: iterative diffusion denoising over the latent sequence. */
        const char *vector_inputs[] = {
            "noisy_latent",
            "text_emb",
            "style_ttl",
            "text_mask",
            "latent_mask",
            "current_step",
            "total_step",
        };
        const OrtValue *vector_values[] = {
            xt_value,
            text_emb_value,
            style_ttl_value,
            text_mask_value,
            latent_mask_value,
            current_step_value,
            total_step_value,
        };
        const char *vector_outputs[] = {engine->vector_output_name};
        OrtValue *next_xt = NULL;
        if (ort_status_ok(engine->ort,
                          engine->ort->Run(engine->vector_session,
                                           NULL,
                                           vector_inputs,
                                           vector_values,
                                           7,
                                           vector_outputs,
                                           1,
                                           &next_xt),
                          error,
                          error_len) != 0) {
            goto done;
        }

        release_ort_value(engine->ort, &current_step_value);
        release_ort_value(engine->ort, &xt_value);
        xt_value = next_xt;
    }

    const char *vocoder_inputs[] = {"latent"};
    const OrtValue *vocoder_values[] = {xt_value};
    const char *vocoder_outputs[] = {engine->vocoder_output_name};
    /* Stage 4: decode denoised latent to raw waveform samples. */
    if (ort_status_ok(engine->ort,
                      engine->ort->Run(engine->vocoder_session,
                                       NULL,
                                       vocoder_inputs,
                                       vocoder_values,
                                       1,
                                       vocoder_outputs,
                                       1,
                                       &vocoder_value),
                      error,
                      error_len) != 0) {
        goto done;
    }

    float *wav_data = NULL;
    size_t wav_count = 0;
    if (copy_float_tensor(engine, vocoder_value, &wav_data, &wav_count, error, error_len) != 0) {
        goto done;
    }

    /* Trim vocoder output to the predicted duration (may be shorter than tensor). */
    size_t trim_count = (size_t)((double)engine->sample_rate * (double)duration_seconds);
    if (trim_count > wav_count) {
        trim_count = wav_count;
    }
    if (trim_count == 0) {
        free(wav_data);
        set_error(error, error_len, "vocoder returned no usable audio samples");
        goto done;
    }

    out_audio->samples = wav_data;
    out_audio->sample_count = trim_count;
    out_audio->sample_rate = engine->sample_rate;
    out_audio->duration_seconds = (float)trim_count / (float)engine->sample_rate;
    ok = 0;

done:
    if (ok != 0) {
        jairis_tts_audio_free(out_audio);
    }
    /* Tear down per-chunk ONNX tensors and temporary latent buffers. */
    text_tensors_free(&text);
    release_ort_value(engine->ort, &text_ids_value);
    release_ort_value(engine->ort, &text_mask_value);
    release_ort_value(engine->ort, &style_dp_value);
    release_ort_value(engine->ort, &style_ttl_value);
    release_ort_value(engine->ort, &duration_value);
    release_ort_value(engine->ort, &text_emb_value);
    release_ort_value(engine->ort, &latent_mask_value);
    release_ort_value(engine->ort, &total_step_value);
    release_ort_value(engine->ort, &current_step_value);
    release_ort_value(engine->ort, &xt_value);
    release_ort_value(engine->ort, &vocoder_value);
    free(noisy_latent);
    free(latent_mask);
    return ok;
}

/* Return 1 for punctuation or whitespace where long text may be split. */
static int is_split_boundary(UChar32 cp) {
    return u_isUWhiteSpace(cp) || cp == '.' || cp == '!' || cp == '?' || cp == ';' || cp == ':' ||
           cp == ',' || cp == 0x3002 || cp == 0x3001 || cp == 0xFF01 || cp == 0xFF1F;
}

/* Split UTF-8 text into chunks under a language-specific character limit. */
static int split_text_utf8(const char *text, const char *lang, char ***out_chunks, size_t *out_count, char *error, size_t error_len) {
    /* CJK languages use a lower limit because each character carries more audio. */
    int max_chars = (strcmp(lang, "ko") == 0 || strcmp(lang, "ja") == 0) ? 120 : 300;
    int32_t len = (int32_t)strlen(text);
    size_t cap = 4;
    size_t count = 0;
    char **chunks = (char **)calloc(cap, sizeof(char *));
    if (!chunks) {
        set_error(error, error_len, "out of memory splitting text");
        return -1;
    }

    int32_t start = 0;
    while (start < len) {
        while (start < len && (text[start] == ' ' || text[start] == '\t' || text[start] == '\n' || text[start] == '\r')) {
            start++;
        }
        if (start >= len) {
            break;
        }

        int32_t pos = start;
        int32_t preferred = -1;
        int char_count = 0;
        while (pos < len && char_count < max_chars) {
            int32_t before = pos;
            UChar32 cp = 0;
            U8_NEXT(text, pos, len, cp);
            if (cp < 0) {
                for (size_t i = 0; i < count; i++) {
                    free(chunks[i]);
                }
                free(chunks);
                set_error(error, error_len, "invalid UTF-8 input text");
                return -1;
            }
            char_count++;
            /* Remember the last boundary inside the window for a clean break. */
            if (is_split_boundary(cp) && pos > start) {
                preferred = pos;
            }
            if (pos == before) {
                break;
            }
        }

        int32_t end = pos;
        if (pos < len && preferred > start) {
            end = preferred;
        }
        if (end <= start) {
            /* No boundary found: hard-split at max_chars. */
            end = pos;
        }

        char *chunk = dup_range_trim_ascii(text, (size_t)start, (size_t)end);
        if (!chunk) {
            for (size_t i = 0; i < count; i++) {
                free(chunks[i]);
            }
            free(chunks);
            set_error(error, error_len, "out of memory creating text chunk");
            return -1;
        }

        if (chunk[0] != '\0') {
            if (count == cap) {
                cap *= 2;
                char **next = (char **)realloc(chunks, cap * sizeof(char *));
                if (!next) {
                    free(chunk);
                    for (size_t i = 0; i < count; i++) {
                        free(chunks[i]);
                    }
                    free(chunks);
                    set_error(error, error_len, "out of memory growing text chunks");
                    return -1;
                }
                chunks = next;
            }
            chunks[count++] = chunk;
        } else {
            free(chunk);
        }

        start = end;
    }

    if (count == 0) {
        free(chunks);
        set_error(error, error_len, "text must not be empty");
        return -1;
    }

    *out_chunks = chunks;
    *out_count = count;
    return 0;
}

/* Free an array of heap-allocated chunk strings. */
static void free_chunks(char **chunks, size_t count) {
    if (!chunks) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        free(chunks[i]);
    }
    free(chunks);
}

/* Synthesize speech: split text, infer each chunk, concatenate with pauses. */
int jairis_tts_synthesize(
    JairisTtsEngine *engine,
    const JairisTtsStyle *style,
    const JairisTtsSynthesizeOptions *options,
    JairisTtsAudio *out_audio,
    char *error,
    size_t error_len) {
    if (!engine || !style || !options || !out_audio) {
        set_error(error, error_len, "engine, style, options, and out_audio are required");
        return -1;
    }
    memset(out_audio, 0, sizeof(*out_audio));

    const char *text = options->text;
    const char *lang = options->lang ? options->lang : JAIRIS_TTS_DEFAULT_LANG;
    int total_step = options->total_step;
    float speed = options->speed;

    if (!text) {
        set_error(error, error_len, "text is required");
        return -1;
    }
    if (!is_supported_lang(lang)) {
        set_error(error, error_len, "unsupported language code: %s", lang);
        return -1;
    }
    if (total_step <= 0) {
        set_error(error, error_len, "total_step must be a positive integer");
        return -1;
    }
    if (!(speed > 0.0f) || !isfinite(speed)) {
        set_error(error, error_len, "speed must be a positive float");
        return -1;
    }
    if (style->ttl_dims[0] != 1 || style->dp_dims[0] != 1) {
        set_error(error, error_len, "single-text synthesis requires a single style batch");
        return -1;
    }

    char **chunks = NULL;
    size_t chunk_count = 0;
    if (split_text_utf8(text, lang, &chunks, &chunk_count, error, error_len) != 0) {
        return -1;
    }

    Rng64 rng = {0};
    if (options->deterministic) {
        rng.state = options->seed ? options->seed : UINT64_C(0x9E3779B97F4A7C15);
    } else {
        /* Mix time, stack address, and a constant for non-deterministic runs. */
        rng.state = (uint64_t)time(NULL) ^ (uintptr_t)&rng ^ UINT64_C(0xD1B54A32D192ED03);
    }
    if (rng.state == 0) {
        rng.state = UINT64_C(0x9E3779B97F4A7C15);
    }

    FloatBuffer combined = {0};
    float duration = 0.0f;
    int ok = -1;

    for (size_t i = 0; i < chunk_count; i++) {
        if (i > 0) {
            /* 300 ms silence between consecutive chunks. */
            size_t silence_count = (size_t)(0.3f * (float)engine->sample_rate);
            if (float_buffer_append_zeros(&combined, silence_count) != 0) {
                set_error(error, error_len, "out of memory appending chunk silence");
                goto done;
            }
            duration += (float)silence_count / (float)engine->sample_rate;
        }

        JairisTtsAudio chunk_audio = {0};
        if (infer_chunk(engine, style, chunks[i], lang, total_step, speed, &rng, &chunk_audio, error, error_len) != 0) {
            goto done;
        }
        if (float_buffer_append(&combined, chunk_audio.samples, chunk_audio.sample_count) != 0) {
            jairis_tts_audio_free(&chunk_audio);
            set_error(error, error_len, "out of memory appending chunk audio");
            goto done;
        }
        duration += chunk_audio.duration_seconds;
        jairis_tts_audio_free(&chunk_audio);
    }

    out_audio->samples = combined.data;
    out_audio->sample_count = combined.len;
    out_audio->sample_rate = engine->sample_rate;
    out_audio->duration_seconds = duration;
    combined.data = NULL;
    combined.len = 0;
    combined.cap = 0;
    ok = 0;

done:
    free(combined.data);
    free_chunks(chunks, chunk_count);
    if (ok != 0) {
        jairis_tts_audio_free(out_audio);
    }
    return ok;
}

/* Free sample buffer owned by a JairisTtsAudio result. */
void jairis_tts_audio_free(JairisTtsAudio *audio) {
    if (!audio) {
        return;
    }
    free(audio->samples);
    memset(audio, 0, sizeof(*audio));
}

/* Write mono float PCM audio to a 16-bit WAV file via libsndfile. */
int jairis_tts_write_wav(
    const char *path,
    const JairisTtsAudio *audio,
    char *error,
    size_t error_len) {
    if (!path || !audio || !audio->samples || audio->sample_count == 0 || audio->sample_rate <= 0) {
        set_error(error, error_len, "valid path and non-empty audio are required");
        return -1;
    }

    SF_INFO info;
    memset(&info, 0, sizeof(info));
    info.samplerate = audio->sample_rate;
    info.channels = 1;
    info.format = SF_FORMAT_WAV | SF_FORMAT_PCM_16;

    SNDFILE *file = sf_open(path, SFM_WRITE, &info);
    if (!file) {
        set_error(error, error_len, "failed to open WAV output %s: %s", path, sf_strerror(NULL));
        return -1;
    }

    sf_count_t written = sf_write_float(file, audio->samples, (sf_count_t)audio->sample_count);
    int close_status = sf_close(file);
    /* libsndfile converts float [-1,1] samples to 16-bit PCM on write. */
    if (written != (sf_count_t)audio->sample_count) {
        set_error(error, error_len, "short WAV write to %s", path);
        return -1;
    }
    if (close_status != 0) {
        set_error(error, error_len, "failed to close WAV output %s", path);
        return -1;
    }
    return 0;
}
