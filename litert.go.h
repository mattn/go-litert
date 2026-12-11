#ifndef GO_LITERT_H
#define GO_LITERT_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

// cgo cannot access bit fields nor anonymous unions, so the helpers below
// read and write those for Go.

static inline void litert_env_option_string(LiteRtEnvOption* o,
                                            LiteRtEnvOptionTag tag,
                                            const char* s) {
  o->tag = tag;
  o->value.type = kLiteRtAnyTypeString;
  o->value.str_value = s;
}

static inline void litert_env_option_int(LiteRtEnvOption* o,
                                         LiteRtEnvOptionTag tag, int64_t v) {
  o->tag = tag;
  o->value.type = kLiteRtAnyTypeInt;
  o->value.int_value = v;
}

static inline int litert_layout_rank(const LiteRtLayout* l) { return l->rank; }

static inline void litert_layout_set(LiteRtLayout* l, int rank,
                                     const int32_t* dims) {
  memset(l, 0, sizeof(*l));
  l->rank = rank;
  l->has_strides = 0;
  for (int i = 0; i < rank && i < LITERT_TENSOR_MAX_RANK; i++) {
    l->dimensions[i] = dims[i];
  }
}

static inline void litert_free(void* p) { free(p); }

static inline LiteRtStatus litert_create_string_opaque_options(
    const char* identifier, const char* payload, LiteRtOpaqueOptions* opts) {
  // The payload is owned by the opaque options and released with free().
  size_t n = strlen(payload) + 1;
  char* p = (char*)malloc(n);
  if (p == NULL) return kLiteRtStatusErrorMemoryAllocationFailure;
  memcpy(p, payload, n);
  LiteRtStatus st = LiteRtCreateOpaqueOptions(identifier, p, litert_free, opts);
  if (st != kLiteRtStatusOk) free(p);
  return st;
}

#endif
