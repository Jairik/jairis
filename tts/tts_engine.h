#ifndef JAIRIS_TTS_ENGINE_H
#define JAIRIS_TTS_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define JAIRIS_TTS_DEFAULT_MODEL_DIR "supertonic3/onnx"
#define JAIRIS_TTS_DEFAULT_STYLE_PATH "tts/styles/Big-Black-Dude/Big-Black-Dude.json"
#define JAIRIS_TTS_DEFAULT_OUTPUT_DIR "samples"
#define JAIRIS_TTS_DEFAULT_LANG "en"
#define JAIRIS_TTS_DEFAULT_TOTAL_STEP 6
#define JAIRIS_TTS_DEFAULT_SPEED 1.05f

typedef struct JairisTtsEngine JairisTtsEngine;

typedef struct JairisTtsEngineConfig {
    const char *model_dir;
    int intra_op_num_threads;
    int inter_op_num_threads;
} JairisTtsEngineConfig;

typedef struct JairisTtsStyle {
    float *ttl;
    int64_t ttl_dims[3];
    size_t ttl_count;

    float *dp;
    int64_t dp_dims[3];
    size_t dp_count;

    char *path;
    char *voice_name;
} JairisTtsStyle;

typedef struct JairisTtsSynthesizeOptions {
    const char *text;
    const char *lang;
    int total_step;
    float speed;

    /*
     * If deterministic is non-zero, seed is used for latent initialization.
     * Otherwise a process-local time/address seed is used.
     */
    int deterministic;
    uint64_t seed;
} JairisTtsSynthesizeOptions;

typedef struct JairisTtsAudio {
    float *samples;
    size_t sample_count;
    int sample_rate;
    float duration_seconds;
} JairisTtsAudio;

void jairis_tts_engine_config_defaults(JairisTtsEngineConfig *config);
void jairis_tts_synthesize_options_defaults(JairisTtsSynthesizeOptions *options);

int jairis_tts_engine_create(
    const JairisTtsEngineConfig *config,
    JairisTtsEngine **out_engine,
    char *error,
    size_t error_len);

void jairis_tts_engine_free(JairisTtsEngine *engine);

int jairis_tts_style_load(
    const char *style_path,
    JairisTtsStyle *out_style,
    char *error,
    size_t error_len);

void jairis_tts_style_free(JairisTtsStyle *style);

int jairis_tts_synthesize(
    JairisTtsEngine *engine,
    const JairisTtsStyle *style,
    const JairisTtsSynthesizeOptions *options,
    JairisTtsAudio *out_audio,
    char *error,
    size_t error_len);

void jairis_tts_audio_free(JairisTtsAudio *audio);

int jairis_tts_write_wav(
    const char *path,
    const JairisTtsAudio *audio,
    char *error,
    size_t error_len);

const char *jairis_tts_style_voice_name(const JairisTtsStyle *style);

#ifdef __cplusplus
}
#endif

#endif
