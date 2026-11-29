#include <heyoka/config.hpp>

#include <algorithm>
#include <cassert>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>
#include <boost/predef/architecture/x86/64.h>

#if BOOST_ARCH_X86_64

#include <xmmintrin.h>

#endif

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/integer.hpp>
#include <mp++/real.hpp>

#include <heyoka/detail/type_traits.hpp>
#include <heyoka/expression.hpp>
#include <heyoka/kw.hpp>
#include <heyoka/mdspan.hpp>
#include <heyoka/taylor.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

namespace heyoka_test
{

const mppp::real approximately<mppp::real>::default_tol(100);

approximately<mppp::real>::approximately(mppp::real x, mppp::real eps_mul)
    : m_value(std::move(x)), m_eps_mul(std::move(eps_mul), m_value.get_prec())
{
}

template <>
bool operator== <mppp::real>(const mppp::real &cmp, const approximately<mppp::real> &a)
{
    using std::abs;

    assert(a.m_value.get_prec() == cmp.get_prec());

    // NOTE: for consistency with the epsilons returned for the other
    // types, we return here 2**-(prec - 1). See:
    // https://en.wikipedia.org/wiki/Machine_epsilon
    const auto tol = mppp::real{1ul, -(a.m_value.get_prec() - 1), a.m_value.get_prec()} * a.m_eps_mul;

    if (abs(cmp) < tol) {
        return abs(cmp - a.m_value) <= tol;
    } else {
        return abs((cmp - a.m_value) / cmp) <= tol;
    }
}

template <>
std::ostream &operator<< <mppp::real>(std::ostream &os, const approximately<mppp::real> &a)
{
    return os << a.m_value.to_string();
}

template <typename T>
std::vector<T> tc_to_jet(const heyoka::taylor_adaptive<T> &ta)
{
    const auto dim = ta.get_dim();
    const auto order = ta.get_order();

    std::vector<T> retval;
    retval.reserve((order + 1u) * dim);

    using tc_span_t = heyoka::mdspan<const T, heyoka::dextents<unsigned, 2>>;
    tc_span_t tc_span(ta.get_tc().data(), dim, order + 1u);

    for (auto j = 0u; j < order + 1u; ++j) {
        for (auto i = 0u; i < dim; ++i) {
            retval.push_back(tc_span(i, j));
        }
    }

    return retval;
}

template <typename T>
std::vector<T> tc_to_jet(const heyoka::taylor_adaptive_batch<T> &ta)
{
    const auto batch_size = ta.get_batch_size();
    const auto dim = ta.get_dim();
    const auto order = ta.get_order();

    std::vector<T> retval;
    retval.reserve((order + 1u) * dim * batch_size);

    using tc_span_t = heyoka::mdspan<const T, heyoka::dextents<unsigned, 3>>;
    tc_span_t tc_span(ta.get_tc().data(), dim, order + 1u, batch_size);

    for (auto j = 0u; j < order + 1u; ++j) {
        for (auto i = 0u; i < dim; ++i) {
            for (auto k = 0u; k < batch_size; ++k) {
                retval.push_back(tc_span(i, j, k));
            }
        }
    }

    return retval;
}

template std::vector<float> tc_to_jet(const heyoka::taylor_adaptive<float> &);
template std::vector<double> tc_to_jet(const heyoka::taylor_adaptive<double> &);

template std::vector<float> tc_to_jet(const heyoka::taylor_adaptive_batch<float> &);
template std::vector<double> tc_to_jet(const heyoka::taylor_adaptive_batch<double> &);

#if defined(HEYOKA_HAVE_LONG_DOUBLE)

template std::vector<long double> tc_to_jet(const heyoka::taylor_adaptive<long double> &);
template std::vector<long double> tc_to_jet(const heyoka::taylor_adaptive_batch<long double> &);

#endif

#if defined(HEYOKA_HAVE_REAL128)

template std::vector<mppp::real128> tc_to_jet(const heyoka::taylor_adaptive<mppp::real128> &);
template std::vector<mppp::real128> tc_to_jet(const heyoka::taylor_adaptive_batch<mppp::real128> &);

#endif

template std::vector<mppp::real> tc_to_jet(const heyoka::taylor_adaptive<mppp::real> &);

template <typename T>
void compare_batch_scalar(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &sys, unsigned opt_level,
                          bool high_accuracy, bool compact_mode, std::mt19937 &rng, float lb, float ub, T tol)
{
    namespace kw = heyoka::kw;

    const auto dim = sys.size();

    std::uniform_real_distribution<float> dist(lb, ub);

    for (auto batch_size : {2u, 4u, 8u, 5u}) {
        // Randomly-generate the batch initial state.
        std::vector<T> orig_batch_state(batch_size * dim);
        std::ranges::generate(orig_batch_state, [&dist, &rng]() { return T{dist(rng)}; });

        // Randomly-generate the batch initial time.
        std::vector<T> orig_batch_time(batch_size);
        std::ranges::generate(orig_batch_time, [&dist, &rng]() { return T{dist(rng)}; });

        auto ta = heyoka::taylor_adaptive<T>{sys,
                                             std::vector<T>(dim),
                                             kw::tol = .1,
                                             kw::high_accuracy = high_accuracy,
                                             kw::compact_mode = compact_mode,
                                             kw::opt_level = opt_level};

        auto ta_batch = heyoka::taylor_adaptive_batch<T>{sys,
                                                         orig_batch_state,
                                                         batch_size,
                                                         kw::tol = .1,
                                                         kw::high_accuracy = high_accuracy,
                                                         kw::compact_mode = compact_mode,
                                                         kw::opt_level = opt_level,
                                                         kw::time = orig_batch_time};

        // Take the batch step.
        ta_batch.step(true);

        // Fetch the Taylor coefficients.
        const auto jet_batch = tc_to_jet(ta_batch);

        for (auto batch_idx = 0u; batch_idx < batch_size; ++batch_idx) {
            for (auto i = 0ul; i < dim; ++i) {
                ta.get_state_data()[i] = orig_batch_state[i * batch_size + batch_idx];
            }

            ta.set_time(orig_batch_time[batch_idx]);

            ta.step(true);

            const auto jet_scalar = tc_to_jet(ta);

            for (auto i = 0ul; i < dim * 4ul; ++i) {
                REQUIRE(jet_scalar[i] == approximately(jet_batch[i * batch_size + batch_idx], tol));
            }
        }
    }
}

template void compare_batch_scalar<float>(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &,
                                          unsigned, bool, bool, std::mt19937 &, float, float, float);
template void compare_batch_scalar<double>(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &,
                                           unsigned, bool, bool, std::mt19937 &, float, float, double);

#if defined(HEYOKA_HAVE_LONG_DOUBLE)

template void compare_batch_scalar<long double>(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &,
                                                unsigned, bool, bool, std::mt19937 &, float, float, long double);

#endif

#if defined(HEYOKA_HAVE_REAL128)

template void
compare_batch_scalar<mppp::real128>(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &, unsigned,
                                    bool, bool, std::mt19937 &, float, float, mppp::real128);

#endif

// Convert the finite value x of type T exactly to a rational.
//
// For mppp::real, x is decomposed exactly as n * 2**e, with n an integer. For the other types, x is written as m * 2**e
// via frexp(), with 0.5 <= |m| < 1, and m is split into a sum of doubles, each of which is converted exactly: at each
// step, d is m rounded to double, the subtraction m - d is exact by Sterbenz's lemma (d is within a factor 2 of m), and
// the remainder is renormalised via frexp(). Because m is always in [0.5, 1) in absolute value when it is converted to
// double, the conversion never underflows or overflows, whatever the exponent of x.
template <typename T>
boost::multiprecision::cpp_rational to_rat(T x)
{
    using rat = boost::multiprecision::cpp_rational;
    using int_t = boost::multiprecision::cpp_int;

    // Helper to compute 2**e as a rational.
    const auto pow2 = [](long long e) { return e >= 0 ? rat(int_t(1) << e) : rat(int_t(1), int_t(1) << -e); };

    if constexpr (std::is_same_v<T, mppp::real>) {
        // NOTE: zero must be handled separately, because for zero mpfr_get_z_2exp() returns the minimum exponent of
        // MPFR (e.g., 1 - 2**30), and computing 2**e would be prohibitively expensive.
        if (x.zero_p()) {
            return rat(0);
        }

        mppp::integer<1> n;
        const auto e = mppp::get_z_2exp(n, x);

        return rat(int_t(n.to_string())) * pow2(e);
    } else {
        using std::frexp;

        rat ret = 0;

        int e = 0;
        auto m = frexp(x, &e);

        while (m != 0) {
            const auto d = static_cast<double>(m);
            ret += rat(d) * pow2(e);
            m -= static_cast<T>(d);

            // Renormalise the remainder.
            int e_rem = 0;
            m = frexp(m, &e_rem);
            e += e_rem;
        }

        return ret;
    }
}

template boost::multiprecision::cpp_rational to_rat<float>(float x);
template boost::multiprecision::cpp_rational to_rat<double>(double x);
template boost::multiprecision::cpp_rational to_rat<long double>(long double x);

#if defined(HEYOKA_HAVE_REAL128)

template boost::multiprecision::cpp_rational to_rat<mppp::real128>(mppp::real128 x);

#endif

template boost::multiprecision::cpp_rational to_rat<mppp::real>(mppp::real x);

namespace
{

// Add a and b.
template <typename T>
T test_add(T a, T b)
{
    return a + b;
}

// Multiply a and b.
template <typename T>
T test_mul(T a, T b)
{
    return a * b;
}

} // namespace

// Check whether addition in the type T honours the rounding mode set via std::fesetround(). Software-emulated
// quadruple-precision arithmetic may not honour it.
template <typename T>
bool add_honours_rounding()
{
    // NOTE: call through a volatile function pointer, so that the compiler can neither evaluate the addition at compile
    // time nor move it across the changes of rounding mode.
    T (*volatile f)(T, T) = &test_add<T>;

    const T eps = std::numeric_limits<T>::epsilon();

    REQUIRE(std::fesetround(FE_UPWARD) == 0);
    const T res = f(T(1), eps / 4);
    REQUIRE(std::fesetround(FE_TONEAREST) == 0);

    // The exact sum is 1 + eps / 4: rounding up gives 1 + eps, rounding to nearest 1.
    return res > 1;
}

// Check whether multiplication in the type T honours the rounding mode set via std::fesetround(). This is not the case
// for the software-emulated quadruple precision of LLVM's compiler-rt (used, e.g., on FreeBSD), whose multiplication
// always rounds to nearest.
template <typename T>
bool mul_honours_rounding()
{
    // NOTE: call through a volatile function pointer, so that the compiler can neither evaluate the multiplication at
    // compile time nor move it across the changes of rounding mode.
    T (*volatile f)(T, T) = &test_mul<T>;

    const T eps = std::numeric_limits<T>::epsilon();
    const T x = 1 + eps;

    REQUIRE(std::fesetround(FE_UPWARD) == 0);
    const T res = f(x, x);
    REQUIRE(std::fesetround(FE_TONEAREST) == 0);

    // The exact product is 1 + 2 * eps + eps * eps: rounding up gives 1 + 3 * eps, rounding to nearest 1 + 2 * eps.
    return res > 1 + 2 * eps;
}

// Check whether the arithmetic of the type T honours the rounding mode, as required by the tests of the interval
// arithmetic primitives. Only the IEEE binary128 types are checked, via add_honours_rounding() and
// mul_honours_rounding(), because their arithmetic may be software-emulated. The other types are assumed to honour the
// rounding mode.
template <typename T>
bool ival_arith_supported()
{
    if constexpr (heyoka::detail::is_ieee754_binary128<T>) {
        return add_honours_rounding<T>() && mul_honours_rounding<T>();
    } else {
        return true;
    }
}

#if BOOST_ARCH_X86_64

namespace
{

// The types for which heyoka's interval arithmetic operates only on the MXCSR register (i.e., the types which are
// mapped to the LLVM float/double types, see llvm_set_rounding_up()).
template <typename T>
constexpr bool uses_mxcsr = heyoka::detail::is_ieee754_binary32<T> || heyoka::detail::is_ieee754_binary64<T>;

// Mask of the rounding control field (bits 13 and 14) in the MXCSR register.
constexpr unsigned mxcsr_rc_mask = 0x6000;

// Mask of all the bits of the MXCSR register except the rounding control field.
constexpr unsigned mxcsr_non_rc_mask = 0xFFFF9FFF;

// Values of the rounding control field for rounding up and down.
constexpr unsigned mxcsr_rc_up = 0x4000;
constexpr unsigned mxcsr_rc_down = 0x2000;

} // namespace

#endif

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

// Generate a random value of type T approximately uniformly distributed in [lo, hi]. The value is the sum of two
// doubles, thus for the types wider than double it can have up to about 106 significant bits.
template <typename T>
T rand_uniform(std::mt19937 &rng, double lo, double hi)
{
    std::uniform_real_distribution<double> dist(lo, hi);

    // NOTE: the second double is scaled by 2**-53, so that its bits extend those of the first one.
    return static_cast<T>(dist(rng)) + static_cast<T>(dist(rng)) * static_cast<T>(0x1p-53);
}

template bool add_honours_rounding<float>();
template bool add_honours_rounding<double>();
template bool add_honours_rounding<long double>();

template bool mul_honours_rounding<float>();
template bool mul_honours_rounding<double>();
template bool mul_honours_rounding<long double>();

template bool ival_arith_supported<float>();
template bool ival_arith_supported<double>();
template bool ival_arith_supported<long double>();

template int get_rounding<float>();
template int get_rounding<double>();
template int get_rounding<long double>();

template void restore_rounding<float>(int);
template void restore_rounding<double>(int);
template void restore_rounding<long double>(int);

template void set_rounding_up<float>();
template void set_rounding_up<double>();
template void set_rounding_up<long double>();

template void set_rounding_down<float>();
template void set_rounding_down<double>();
template void set_rounding_down<long double>();

template float rand_uniform<float>(std::mt19937 &, double, double);
template double rand_uniform<double>(std::mt19937 &, double, double);
template long double rand_uniform<long double>(std::mt19937 &, double, double);

#if defined(HEYOKA_HAVE_REAL128)

template bool add_honours_rounding<mppp::real128>();
template bool mul_honours_rounding<mppp::real128>();
template bool ival_arith_supported<mppp::real128>();
template int get_rounding<mppp::real128>();
template void restore_rounding<mppp::real128>(int);
template void set_rounding_up<mppp::real128>();
template void set_rounding_down<mppp::real128>();
template mppp::real128 rand_uniform<mppp::real128>(std::mt19937 &, double, double);

#endif

// Generate a random value of type mppp::real with precision prec approximately uniformly distributed in [lo, hi]. As in
// rand_uniform(), the value is the sum of two doubles, thus for the precisions higher than double's it can have up to
// about 106 significant bits.
mppp::real rand_uniform_real(std::mt19937 &rng, double lo, double hi, ::mpfr_prec_t prec)
{
    std::uniform_real_distribution<double> dist(lo, hi);

    const auto a = dist(rng);
    const auto b = dist(rng);

    // NOTE: the second double is scaled by 2**-53, so that its bits extend those of the first one.
    return mppp::real{a, prec} + mppp::real{b, prec} * mppp::real{0x1p-53, prec};
}

// The largest finite value of the type T, as a rational.
//
// NOTE: the largest finite value is (2**p - 1) * 2**(e - p), where p is the number of significand bits and e is the
// maximum exponent, as defined by std::numeric_limits.
template <typename T>
boost::multiprecision::cpp_rational max_rat()
{
    using boost::multiprecision::cpp_int;

    constexpr auto p = static_cast<unsigned>(std::numeric_limits<T>::digits);
    constexpr auto e = static_cast<unsigned>(std::numeric_limits<T>::max_exponent);

    return boost::multiprecision::cpp_rational(((cpp_int(1) << p) - 1) << (e - p));
}

template boost::multiprecision::cpp_rational max_rat<float>();
template boost::multiprecision::cpp_rational max_rat<double>();
template boost::multiprecision::cpp_rational max_rat<long double>();

#if defined(HEYOKA_HAVE_REAL128)

template boost::multiprecision::cpp_rational max_rat<mppp::real128>();

#endif

// The product of the rational c and the interval x.
rat_ival ival_scale(const boost::multiprecision::cpp_rational &c, const rat_ival &x)
{
    if (c >= 0) {
        return {c * x.lo, c * x.hi};
    } else {
        return {c * x.hi, c * x.lo};
    }
}

// The sum of the intervals x and y.
rat_ival ival_add(const rat_ival &x, const rat_ival &y)
{
    return {x.lo + y.lo, x.hi + y.hi};
}

// The binomial coefficient C(m, k), with k <= m.
boost::multiprecision::cpp_int exact_binomial(std::uint32_t m, std::uint32_t k)
{
    boost::multiprecision::cpp_int ret = 1;

    // NOTE: after the iteration i, ret is C(m - k + i, i).
    for (std::uint32_t i = 1; i <= k; ++i) {
        ret = ret * (m - k + i) / i;
    }

    return ret;
}

} // namespace heyoka_test
