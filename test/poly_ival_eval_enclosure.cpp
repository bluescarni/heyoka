// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <cfenv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>
#include <boost/predef/architecture.h>

#if BOOST_ARCH_X86_64

#include <xmmintrin.h>

#endif

#include <llvm/IR/Type.h>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/real.hpp>

#include <heyoka/detail/llvm_helpers.hpp>
#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/detail/type_traits.hpp>
#include <heyoka/kw.hpp>
#include <heyoka/llvm_state.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

// Tests for llvm_add_poly_eval_enclosure().
//
// llvm_add_poly_eval_enclosure() computes an interval [lo, hi] enclosing the value p(h) of a polynomial p at the point
// h. The tests check that [lo, hi] contains the exact value, computed with rationals, that the bounds are valid (never
// NaN, never in the invalid forms [-inf, -inf] and [+inf, +inf]), and that the enclosure is tight up to the rounding
// errors of the interval Horner scheme.

using namespace heyoka;
using namespace heyoka_test;

using Catch::Matchers::Message;

using rat = boost::multiprecision::cpp_rational;

// The polynomial degrees tested.
const std::vector<std::uint32_t> degrees = {0, 1, 2, 3, 4, 7, 10, 20, 40};

// Pointer to a function computing the enclosure of a polynomial at a point. The arguments are the array of
// coefficients, a pointer to the evaluation point h and the output array of size 2 (lo, hi).
template <typename T>
using eval_t = void (*)(const T *, const T *, T *);

// Add to s a function called name computing the enclosure of a polynomial of degree n at a point, with coefficient
// stride stride. fp_t is the scalar LLVM type used in the computation, and T is the corresponding C++ type.
template <typename T>
void add_eval(llvm_state &s, const std::string &name, llvm::Type *fp_t, std::uint32_t n, std::uint32_t stride)
{
    detail::llvm_add_poly_eval_enclosure(s, name, fp_t, n, stride);
}

// Fetch the function called name from the compiled state s.
template <typename T>
eval_t<T> fetch_eval(llvm_state &s, const std::string &name)
{
    return reinterpret_cast<eval_t<T>>(s.jit_lookup(name));
}

// Add to s a function computing the enclosure of a polynomial of degree n (with stride 1) via
// llvm_add_poly_eval_enclosure(), compile s and return a pointer to the function. The scalar LLVM type is deduced
// from T.
template <typename T>
eval_t<T> add_eval(llvm_state &s, std::uint32_t n)
{
    add_eval<T>(s, "eval", detail::to_internal_llvm_type<T>(s), n, 1);

    s.compile();

    return fetch_eval<T>(s, "eval");
}

// Check the enclosure [lo, hi] computed for the polynomial with coefficients cfs (in ascending order) at the point h.
//
// The bounds must never be NaN, and the enclosure must never be in the invalid forms [-inf, -inf] and [+inf, +inf].
// The finite bounds must enclose the exact value p(h). For h == 0, the enclosure must be exactly [c0, c0].
//
// eps is the distance between 1 and the next representable value. max_val is the largest finite value, an empty
// max_val meaning that overflow is not possible. If S = sum |c_i| * |h|**i is at most max_val / 4, the bounds must be
// finite and the width of the enclosure must be at most 8 * (n + 1) * eps * S. Indeed, at each step of the Horner
// scheme each bound is rounded at most twice (once if the multiply-add is fused), each rounding by less than eps
// relative to the rounded value. The magnitude of the bounds at the step of degree k is less than 2 * B_k, where B_k =
// sum_{j >= k} |c_j| * |h|**(j-k), and the error at that step is amplified by |h|**k in the result. Because sum_k B_k *
// |h|**k is at most (n + 1) * S, the bound follows. The magnitudes of the coefficients and of h in the tests ensure
// that subnormal values (whose rounding errors are not relative) do not occur.
template <typename T>
void check_enclosure(const T &lo, const T &hi, const std::vector<T> &cfs, const T &h, const rat &eps,
                     const std::optional<rat> &max_val)
{
    using boost::multiprecision::abs;
    using std::isinf;
    using std::isnan;

    REQUIRE(!isnan(lo));
    REQUIRE(!isnan(hi));
    REQUIRE(!(isinf(lo) && lo > 0));
    REQUIRE(!(isinf(hi) && hi < 0));

    // Compute exactly p(h) and S via Horner's scheme.
    const auto h_rat = to_rat(h);
    rat exact = 0, S = 0;
    for (auto i = cfs.size(); i > 0u; --i) {
        const auto c = to_rat(cfs[i - 1u]);
        exact = exact * h_rat + c;
        S = S * abs(h_rat) + abs(c);
    }

    if (!isinf(lo)) {
        REQUIRE(to_rat(lo) <= exact);
    }
    if (!isinf(hi)) {
        REQUIRE(exact <= to_rat(hi));
    }

    if (h == 0) {
        REQUIRE(lo == cfs[0]);
        REQUIRE(hi == cfs[0]);
    }

    if (!max_val || S <= *max_val / 4) {
        REQUIRE(!isinf(lo));
        REQUIRE(!isinf(hi));

        const auto op1 = cfs.size();
        REQUIRE(to_rat(hi) - to_rat(lo) <= 8 * op1 * eps * S);
    }
}

// Check that eval (a function for polynomials of degree 1) rounds outward, using the polynomial 1 + x and h = +-eps/4,
// where eps is the distance between 1 and the next representable value:
//
// - for h = eps/4, the exact value 1 + eps/4 must be enclosed in [1, 1 + eps],
// - for h = -eps/4, the exact value 1 - eps/4 must be enclosed in [1 - eps/2, 1] (1 - eps/2 being the value
//   preceding 1).
//
// In both cases, rounding to nearest would produce [1, 1], which does not enclose the exact value. The expected
// enclosures are the same whether the multiply-adds are fused or decomposed.
template <typename T>
void check_rounding_direction(eval_t<T> eval, const T &one, const T &eps)
{
    const std::vector<T> cfs = {one, one};
    std::vector<T> enc(2, one);

    T h = eps / 4;
    if constexpr (std::same_as<T, mppp::real>) {
        // NOTE: mixed operations between mppp::real and integral values may increase the precision of the result,
        // whereas all the mppp::real values passed to eval must have the precision of eps. The rounding is exact,
        // because eps / 4 is a power of 2.
        h.prec_round(eps.get_prec());
    }
    eval(cfs.data(), &h, enc.data());
    REQUIRE(enc == std::vector<T>{one, one + eps});

    const T mh = -h;
    eval(cfs.data(), &mh, enc.data());
    REQUIRE(enc == std::vector<T>{one - eps / 2, one});
}

std::mt19937 rng(42);

// Generate a random value of type T of magnitude between about 0.1 and 10, with random sign.
template <typename T>
T rand_h()
{
    std::bernoulli_distribution sign;

    const auto ret = rand_uniform<T>(rng, 0.1, 10.);

    return sign(rng) ? -ret : ret;
}

// Generate random polynomial coefficients of type T for a polynomial of degree n, in [-10, 10].
//
// NOTE: every third coefficient is zero.
template <typename T>
std::vector<T> rand_cfs(std::uint32_t n)
{
    std::vector<T> cfs(n + 1u);
    for (std::uint32_t i = 0; i <= n; ++i) {
        cfs[i] = (i % 3u == 2u) ? T(0) : rand_uniform<T>(rng, -10., 10.);
    }

    return cfs;
}

TEST_CASE("random")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        const auto eps = to_rat(std::numeric_limits<fp_t>::epsilon());
        const std::optional<rat> max_val = max_rat<fp_t>();

        for (const auto n : degrees) {
            for (const auto opt_level : {0u, 3u}) {
                llvm_state s{kw::opt_level = opt_level};
                const auto eval = add_eval<fp_t>(s, n);

                for (auto trial = 0; trial < 20; ++trial) {
                    const auto cfs = rand_cfs<fp_t>(n);

                    // Generate h. The first two trials use h = 0 and h = -0.
                    const auto h = (trial == 0) ? fp_t(0) : ((trial == 1) ? -fp_t(0) : rand_h<fp_t>());

                    std::vector<fp_t> enc(2);
                    eval(cfs.data(), &h, enc.data());

                    check_enclosure(enc[0], enc[1], cfs, h, eps, max_val);
                }
            }
        }
    });
}

TEST_CASE("rounding direction")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        for (const auto opt_level : {0u, 3u}) {
            llvm_state s{kw::opt_level = opt_level};
            const auto eval = add_eval<fp_t>(s, 1);

            check_rounding_direction(eval, fp_t(1), std::numeric_limits<fp_t>::epsilon());
        }
    });
}

TEST_CASE("overflow")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        if (!ival_arith_supported<fp_t>()) {
            WARN("Skipping the test: the arithmetic does not honour the rounding mode on this platform");
            return;
        }

        const auto inf = static_cast<fp_t>(std::numeric_limits<double>::infinity());
        const auto max_val = std::numeric_limits<fp_t>::max();

        // |h| = 2**e is finite, while |h|**2 = 2**(max_exponent + 2) overflows.
        const auto e = std::numeric_limits<fp_t>::max_exponent / 2 + 1;
        fp_t abs_h(1);
        for (auto i = 0; i < e; ++i) {
            abs_h *= 2;
        }

        // The input polynomial is 1 + x + x**2.
        const std::vector<fp_t> cfs = {fp_t(1), fp_t(1), fp_t(1)};

        for (const auto opt_level : {0u, 3u}) {
            llvm_state s{kw::opt_level = opt_level};
            const auto eval = add_eval<fp_t>(s, 2);

            std::vector<fp_t> enc(2);

            // For both signs of h, the exact value is larger than max_val. The upper bound of the last multiply-add
            // overflows to +inf, whereas its lower bound (computed while rounding the negated lower bound up) stops at
            // max_val.
            for (const auto h : {abs_h, -abs_h}) {
                eval(cfs.data(), &h, enc.data());
                REQUIRE(enc == std::vector<fp_t>{max_val, inf});
            }
        }
    });
}

TEST_CASE("stride")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        const auto nan = std::numeric_limits<fp_t>::quiet_NaN();

        for (const auto n : degrees) {
            for (const auto stride : {2u, 3u, 7u}) {
                llvm_state s;
                auto *const fp_llvm_t = detail::to_internal_llvm_type<fp_t>(s);
                add_eval<fp_t>(s, "eval_1", fp_llvm_t, n, 1);
                add_eval<fp_t>(s, "eval_s", fp_llvm_t, n, stride);
                s.compile();
                const auto eval_1 = fetch_eval<fp_t>(s, "eval_1");
                const auto eval_s = fetch_eval<fp_t>(s, "eval_s");

                for (auto trial = 0; trial < 10; ++trial) {
                    const auto cfs = rand_cfs<fp_t>(n);
                    const auto h = rand_h<fp_t>();

                    // Spread the coefficients with the given stride, filling the gaps with NaNs, which must never be
                    // read.
                    std::vector<fp_t> cfs_s(n * stride + 1u, nan);
                    for (std::uint32_t i = 0; i <= n; ++i) {
                        cfs_s[i * stride] = cfs[i];
                    }

                    std::vector<fp_t> enc_1(2), enc_s(2);
                    eval_1(cfs.data(), &h, enc_1.data());
                    eval_s(cfs_s.data(), &h, enc_s.data());

                    // The results must be identical.
                    REQUIRE(enc_s == enc_1);
                }
            }
        }
    });
}

TEST_CASE("errors")
{
    llvm_state s;
    auto *fp_t = detail::to_internal_llvm_type<double>(s);

    // A global value with the same name exists already.
    detail::llvm_add_poly_eval_enclosure(s, "eval", fp_t, 3, 1);
    REQUIRE_THROWS_MATCHES(detail::llvm_add_poly_eval_enclosure(s, "eval", fp_t, 3, 1), std::invalid_argument,
                           Message("Unable to create an LLVM function with name 'eval' - a global value with the same "
                                   "name already exists in the module"));

    // n * stride overflows std::uint32_t.
    REQUIRE_THROWS_MATCHES(
        detail::llvm_add_poly_eval_enclosure(s, "eval_2", fp_t, std::numeric_limits<std::uint32_t>::max(), 2),
        std::overflow_error, Message("Overflow detected in llvm_add_poly_eval_enclosure()"));
}

#if BOOST_ARCH_X86_64

// The types for which the function operates only on the MXCSR register (i.e., the types which are mapped to the LLVM
// float/double types, see llvm_set_rounding_up()).
template <typename T>
constexpr bool uses_mxcsr = detail::is_ieee754_binary32<T> || detail::is_ieee754_binary64<T>;

// Mask of the rounding control field (bits 13 and 14) in the MXCSR register.
constexpr unsigned mxcsr_rc_mask = 0x6000;

// Mask of all the bits of the MXCSR register except the rounding control field.
constexpr unsigned mxcsr_non_rc_mask = 0xFFFF9FFF;

// Values of the rounding control field for rounding up and down.
constexpr unsigned mxcsr_rc_up = 0x4000;
constexpr unsigned mxcsr_rc_down = 0x2000;

#endif

// Fetch the rounding mode for the floating-point type T in the same way as the function does (see
// llvm_set_rounding_up()): on x86-64 with float/double, the rounding control field of the MXCSR register, otherwise the
// value returned by std::fegetround().
template <typename T>
int get_rounding()
{
#if BOOST_ARCH_X86_64
    if constexpr (uses_mxcsr<T>) {
        return static_cast<int>(_mm_getcsr() & mxcsr_rc_mask);
    } else {
        return std::fegetround();
    }
#else
    return std::fegetround();
#endif
}

// Restore the rounding mode r returned by get_rounding() for the floating-point type T.
template <typename T>
void restore_rounding(int r)
{
#if BOOST_ARCH_X86_64
    if constexpr (uses_mxcsr<T>) {
        _mm_setcsr((_mm_getcsr() & mxcsr_non_rc_mask) | static_cast<unsigned>(r));
    } else {
        REQUIRE(std::fesetround(r) == 0);
    }
#else
    REQUIRE(std::fesetround(r) == 0);
#endif
}

// Set the rounding mode for the floating-point type T to rounding up, in the same way as get_rounding().
template <typename T>
void set_rounding_up()
{
#if BOOST_ARCH_X86_64
    if constexpr (uses_mxcsr<T>) {
        _mm_setcsr((_mm_getcsr() & mxcsr_non_rc_mask) | mxcsr_rc_up);
    } else {
        REQUIRE(std::fesetround(FE_UPWARD) == 0);
    }
#else
    REQUIRE(std::fesetround(FE_UPWARD) == 0);
#endif
}

// Set the rounding mode for the floating-point type T to rounding down, in the same way as get_rounding().
template <typename T>
void set_rounding_down()
{
#if BOOST_ARCH_X86_64
    if constexpr (uses_mxcsr<T>) {
        _mm_setcsr((_mm_getcsr() & mxcsr_non_rc_mask) | mxcsr_rc_down);
    } else {
        REQUIRE(std::fesetround(FE_DOWNWARD) == 0);
    }
#else
    REQUIRE(std::fesetround(FE_DOWNWARD) == 0);
#endif
}

TEST_CASE("caller rounding mode")
{
    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);

        const std::uint32_t n = 20;

        llvm_state s;
        const auto eval = add_eval<fp_t>(s, n);

        for (auto trial = 0; trial < 10; ++trial) {
            const auto cfs = rand_cfs<fp_t>(n);
            const auto h = rand_h<fp_t>();

            std::vector<fp_t> enc_orig(2), enc_up(2), enc_down(2);

            // Run the function with the caller's original rounding mode.
            eval(cfs.data(), &h, enc_orig.data());

            // The caller's original rounding mode.
            const auto orig_rounding = get_rounding<fp_t>();

            // NOTE: the test code does not perform any floating-point computation while the caller's rounding mode is
            // changed.

            // Run the function with the caller's rounding mode set to rounding up.
            set_rounding_up<fp_t>();
            const auto rounding_up = get_rounding<fp_t>();
            eval(cfs.data(), &h, enc_up.data());
            const auto rounding_up_after = get_rounding<fp_t>();

            // Run the function with the caller's rounding mode set to rounding down.
            set_rounding_down<fp_t>();
            const auto rounding_down = get_rounding<fp_t>();
            eval(cfs.data(), &h, enc_down.data());
            const auto rounding_down_after = get_rounding<fp_t>();

            restore_rounding<fp_t>(orig_rounding);

            // The caller's rounding mode must be restored.
            REQUIRE(rounding_up_after == rounding_up);
            REQUIRE(rounding_down_after == rounding_down);

            // The output must not depend on the caller's rounding mode.
            REQUIRE(enc_up == enc_orig);
            REQUIRE(enc_down == enc_orig);
        }
    });
}

TEST_CASE("real")
{
    using fp_t = mppp::real;

    for (const auto prec : {11, 53, 113, 200}) {
        const fp_t zero{0, prec};
        const fp_t one{1, prec};

        // eps = 2**(1 - prec) is the distance between 1 and the next value with precision prec.
        const fp_t eps{"0x1p-" + std::to_string(prec - 1), 16, prec};
        const auto eps_rat = to_rat(eps);

        for (const auto n : degrees) {
            for (const auto opt_level : {0u, 3u}) {
                llvm_state s{kw::opt_level = opt_level};

                // NOTE: the function operates on mppp::real values with precision prec. All the mppp::real objects
                // passed to it (inputs and outputs) must have this precision.
                add_eval<fp_t>(s, "eval", detail::internal_llvm_type_like(s, zero), n, 1);
                s.compile();
                const auto eval = fetch_eval<fp_t>(s, "eval");

                // The same checks as in the "random" test case. Overflow is not possible, hence the output must be
                // finite.
                for (auto trial = 0; trial < 20; ++trial) {
                    std::vector<fp_t> cfs(n + 1u, zero);
                    for (std::uint32_t i = 0; i <= n; ++i) {
                        if (i % 3u != 2u) {
                            cfs[i] = rand_uniform_real(rng, -10., 10., prec);
                        }
                    }

                    fp_t h = zero;
                    if (trial == 1) {
                        h = -zero;
                    } else if (trial > 1) {
                        h = rand_uniform_real(rng, 0.1, 10., prec);
                        if (std::bernoulli_distribution{}(rng)) {
                            h = -h;
                        }
                    }

                    std::vector<fp_t> enc(2u, zero);
                    eval(cfs.data(), &h, enc.data());

                    // The function must not alter the precision of the output values.
                    REQUIRE(enc[0].get_prec() == prec);
                    REQUIRE(enc[1].get_prec() == prec);

                    check_enclosure(enc[0], enc[1], cfs, h, eps_rat, std::nullopt);
                }
            }
        }

        // The same check as in the "rounding direction" test case.
        for (const auto opt_level : {0u, 3u}) {
            llvm_state s{kw::opt_level = opt_level};
            add_eval<fp_t>(s, "eval", detail::internal_llvm_type_like(s, zero), 1, 1);
            s.compile();

            check_rounding_direction(fetch_eval<fp_t>(s, "eval"), one, eps);
        }
    }
}
