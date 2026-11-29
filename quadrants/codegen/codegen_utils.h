#pragma once
#include <cstdlib>
#include <string>

#include "quadrants/program/program.h"
#include "quadrants/util/lang_util.h"
#include "quadrants/util/vec_selective.h"

namespace quadrants::lang {

inline bool codegen_vector_type(const CompileConfig &config) {
  return !(config.real_matrix_scalarize || config.force_scalarize_matrix);
}

// V1 vector passthrough (perf/adj-vector-native stage-1): when
// QD_SCALARIZE_VEC_EXEMPT=1, 1-D TensorType[3|4] x f32 values are typed as
// LLVM vectors in codegen even though the scalarize pass ran (the exempt
// class survives it un-split). Must match the exempt predicate in
// transforms/scalarize.cpp. CPU-only: SPIR-V has no TensorType value path.
inline bool scalarize_vec_exempt_enabled() {
  static const bool enabled = [] {
    const char *env = std::getenv("QD_SCALARIZE_VEC_EXEMPT");
    return env != nullptr && std::string(env) == "1";
  }();
  // M1 tensor-native form (QD_TN_NATIVE): listed kernels' reverse compiles arm
  // the exempt value class with the global env unset (per-call bit, outside
  // the static-once lambda). Must track vec_exempt_enabled() in
  // transforms/scalarize.cpp exactly.
  const bool armed = enabled || vecsel::tn_native_for_current_kernel();
  // perf/vec-selective (P2a): per-kernel suppression, must track
  // vec_exempt_enabled() in transforms/scalarize.cpp exactly.
  return armed && !vecsel::suppressed_for_current_kernel();
}

// Exempt-window widening (perf/exempt-widen): inclusive [3, MAXW] instead of
// the enumerated {3, 4}. QD_VEC_EXEMPT_MAXW (default 4 - bit-compatible with
// the historical window; 10 admits the f32[6] / f32[10] spatial-vector shapes
// on CPU arms) widens the LLVM vector typing; llvm_context `get_data_type`
// pow2-pads any width (CPU-10), so <8>/<16> (and wider) need no new typing
// code. Must match the window in transforms/scalarize.cpp
// (`exempt_window_max_width`) and ir/statements.h
// (`is_vector_adstack_slot_dtype`).
inline int codegen_vec_exempt_max_width() {
  static const int max_w = [] {
    const char *env = std::getenv("QD_VEC_EXEMPT_MAXW");
    if (env == nullptr)
      return 4;
    int v = std::atoi(env);
    return v >= 3 ? v : 4;
  }();
  // M2 tn-native lift (see exempt_window_max_width in transforms/scalarize.cpp
  // - must track it exactly): a tn-armed kernel's compile covers the
  // spatial-vector width 6 without the global env.
  const int lift = vecsel::tn_native_exempt_width_lift();
  return lift > max_w ? lift : max_w;
}

inline bool codegen_vec_exempt_value_type(const CompileConfig &config, const Type *dt) {
  if (!scalarize_vec_exempt_enabled() || !arch_is_cpu(config.arch))
    return false;
  const auto *tensor = dt->cast<TensorType>();
  if (tensor == nullptr || tensor->get_shape().size() != 1)
    return false;
  const int n = tensor->get_num_elements();
  return n >= 3 && n <= codegen_vec_exempt_max_width() && tensor->get_element_type() == PrimitiveType::f32;
}

// Parses a C-style printf format string specifier into its constituent parts.
inline std::array<std::string, 5> parse_printf_specifier(std::string spec) {
  // The format string specifiers are of the form:
  // %[<flags>]+[<width>][.<precision>][<length>]<conversion>
  // Where conversion is required in C/C++, others are optional.
  // See https://en.cppreference.com/w/cpp/io/c/fprintf
  // Note that in quadrants we support omitting the conversion, and the leading
  // '%' is ignored.
  const std::regex re = std::regex(
      "%?"
      "([-+ #0]+)?"
      "(\\d+|\\*)?"
      "(\\.(?:\\d+|\\*))?"
      "([hljztL]|hh|ll)?"
      "([csdioxXufFeEaAgGnp])?");
  std::smatch match;
  bool matched = std::regex_match(spec, match, re);
  if (matched == false) {
    QD_ERROR("{} is not a valid printf specifier.", spec)
  }
  std::string flags = match[1];
  std::string width = match[2];
  std::string precision = match[3];
  std::string length = match[4];
  std::string conversion = match[5];

  return {flags, width, precision, length, conversion};
}

// Merges format specifiers with respect to user specified ones and quadrants
// inferred ones.
// For example, when printing an f64:
//   1. user may input:
//     a. '.2f' (the canonical way to control precesion),
//     b. 'e' (use decimal exponent notation),
//     c. '-+10lf' (left align, show sign explicitly, minimum field width is 10
//        characters, print an double),
//     d. '.2' (only specify precision, use default conversion),
//     e. nullopt_t (default),
//   as the specifier.
//   2. quadrants will infer the specifier as '%.12f'.
// We should merge them to:
//   a. '%.2f',
//   b. '%.12e',
//   c. '%-+10.12f' ('lf' means the same thing as 'f'),
//   d. '%.2f',
//   e. '%.12f',
// accordingly.
inline std::string merge_printf_specifier(std::optional<std::string> const &from_user,
                                          std::string const &from_data_type) {
  if (!from_user.has_value()) {
    return from_data_type;
  }
  std::string const &user = from_user.value();

  auto &&[user_flags, user_width, user_precision, user_length, user_conversion] = parse_printf_specifier(user);
  if (user_width == "*" || user_precision == ".*" || user_conversion == "n") {
    QD_ERROR("The {} printf specifier is not supported", user)
  }

  auto &&[_, __, dt_precision, dt_length, dt_conversion] = parse_printf_specifier(from_data_type);

  // Replace user_precision with dt_precision if the former is empty,
  // otherwise use user specified precision.
  if (user_precision.empty()) {
    user_precision = dt_precision;
  }

  // Discard user_length and give warning if it doesn't match with dt_length.
  if (user_length != dt_length) {
    if (!user_length.empty()) {
      QD_WARN("The printf length specifier '{}' is overritten by '{}'", user_length, dt_length);
    }
    user_length = dt_length;
  }

  // Constant for convensions in group.
  constexpr std::string_view signed_group = "di";
  constexpr std::string_view unsigned_group = "oxXu";
  constexpr std::string_view float_group = "fFeEaAgG";

  // Override user_conversion with dt_conversion.
  if (user_conversion != dt_conversion) {
    if (!user_conversion.empty() && user_conversion.back() != dt_conversion.back()) {
      // Preserves user_conversion when user and dt conversions belong to the
      // same group, e.g., when printing unsigned decimal numbers in hexadecimal
      // or octal format, or floating point numbers in exponential notation.
      if ((signed_group.find(user_conversion.back()) != std::string::npos &&
           signed_group.find(dt_conversion.back()) != std::string::npos) ||
          (unsigned_group.find(user_conversion.back()) != std::string::npos &&
           unsigned_group.find(dt_conversion.back()) != std::string::npos) ||
          (float_group.find(user_conversion.back()) != std::string::npos &&
           float_group.find(dt_conversion.back()) != std::string::npos)) {
        dt_conversion.back() = user_conversion.back();
      } else {
        QD_WARN("The printf conversion specifier '{}' is overritten by '{}'", user_conversion, dt_conversion);
      }
    }
    user_conversion = dt_conversion;
  }

  std::string res = "%" + user_flags + user_width + user_precision + user_length + user_conversion;
  QD_TRACE("Merge %{} and {} into {}.", user, from_data_type, res);
  return res;
}

}  // namespace quadrants::lang
