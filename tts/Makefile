CC ?= cc
PKG_CONFIG ?= pkg-config

# Default matches scripts/install-deps.sh layout under /usr/local.
ONNXRUNTIME_ROOT ?= /usr/local

CPPFLAGS += -I.
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic
CFLAGS += $(shell $(PKG_CONFIG) --cflags yyjson sndfile icu-uc 2>/dev/null)
LDLIBS += $(shell $(PKG_CONFIG) --libs yyjson sndfile icu-uc 2>/dev/null) -lonnxruntime -lm

ifneq ($(ONNXRUNTIME_ROOT),)
CPPFLAGS += -I$(ONNXRUNTIME_ROOT)/include
LDFLAGS += -L$(ONNXRUNTIME_ROOT)/lib -Wl,-rpath,$(ONNXRUNTIME_ROOT)/lib
endif

.PHONY: all check-deps clean

all: check-deps tts_infer

check-deps:
	@$(PKG_CONFIG) --exists yyjson sndfile icu-uc || { \
		echo "Missing C dependencies. Install yyjson, libsndfile, ICU, and pkg-config."; \
		exit 1; \
	}
	@printf '#include <onnxruntime_c_api.h>\nint main(void){return 0;}\n' | \
		$(CC) $(CPPFLAGS) -x c - -c -o /tmp/jairis_ort_check.o >/dev/null 2>&1 || { \
		echo "Missing ONNX Runtime C headers. Install ONNX Runtime or set ONNXRUNTIME_ROOT=/path/to/onnxruntime."; \
		exit 1; \
	}

tts_engine.o: tts_engine.c tts_engine.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c tts_engine.c -o $@

tts_cli.o: tts_cli.c tts_engine.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c tts_cli.c -o $@

tts_infer: tts_engine.o tts_cli.o
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

clean:
	rm -f tts_engine.o tts_cli.o tts_infer /tmp/jairis_ort_check.o
