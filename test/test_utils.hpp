// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#ifndef HEYOKA_TEST_UTILS_HPP
#define HEYOKA_TEST_UTILS_HPP

#include <heyoka/config.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ostream>
#include <random>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <boost/algorithm/string/predicate.hpp>
#include <boost/multiprecision/cpp_int.hpp>

#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/containers/xfixed.hpp>
#include <xtensor/core/xshape.hpp>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/real.hpp>

#include <heyoka/expression.hpp>
#include <heyoka/taylor.hpp>

namespace heyoka_test
{

template <typename T>
struct approximately {
    const T m_value;
    const T m_eps_mul;

    explicit approximately(T x, T eps_mul = T(100)) : m_value(x), m_eps_mul(eps_mul) {}
};

template <>
struct approximately<mppp::real> {
    const mppp::real m_value;
    const mppp::real m_eps_mul;

    static const mppp::real default_tol;

    explicit approximately(mppp::real, mppp::real = default_tol);
};

template <typename T>
bool operator==(const T &cmp, const approximately<T> &a)
{
    using std::abs;

    const auto tol = std::numeric_limits<T>::epsilon() * a.m_eps_mul;

    if (abs(cmp) < tol) {
        return abs(cmp - a.m_value) <= tol;
    } else {
        return abs((cmp - a.m_value) / cmp) <= tol;
    }
}

template <>
bool operator== <mppp::real>(const mppp::real &, const approximately<mppp::real> &);

template <typename T>
std::ostream &operator<<(std::ostream &os, const approximately<T> &a)
{
    std::ostringstream oss;
    oss.precision(std::numeric_limits<T>::max_digits10);
    oss << a.m_value;

    return os << oss.str();
}

template <>
std::ostream &operator<< <mppp::real>(std::ostream &, const approximately<mppp::real> &);

// Tuple for_each(). It will apply the input functor f to each element of
// the input tuple tup, sequentially.
template <typename Tuple, typename F>
void tuple_for_each(Tuple &&tup, F &&f)
{
    std::apply(
        [&f](auto &&...items) {
            // NOTE: here we are converting to void the results of the invocations
            // of f. This ensures that we are folding using the builtin comma
            // operator, which implies sequencing:
            // """
            //  Every value computation and side effect of the first (left) argument of the built-in comma operator is
            //  sequenced before every value computation and side effect of the second (right) argument.
            // """
            // NOTE: we are writing this as a right fold, i.e., it will expand as:
            //
            // f(tup[0]), (f(tup[1]), (f(tup[2])...
            //
            // A left fold would also work guaranteeing the same sequencing.
            (void(std::forward<F>(f)(std::forward<decltype(items)>(items))), ...);
        },
        std::forward<Tuple>(tup));
}

// The fixed-precision floating-point types supported by heyoka.
inline const auto fixed_fp_types = std::tuple<float, double
#if defined(HEYOKA_HAVE_LONG_DOUBLE)
                                              ,
                                              long double
#endif
#if defined(HEYOKA_HAVE_REAL128)
                                              ,
                                              mppp::real128
#endif
                                              >{};

template <typename T>
std::array<T, 3> cross(std::array<T, 3> a, std::array<T, 3> b)
{
    auto [a1, a2, a3] = a;
    auto [b1, b2, b3] = b;

    return {a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1};
}

template <typename T>
T dot(std::array<T, 3> a, std::array<T, 3> b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T>
T norm2(std::array<T, 3> x)
{
    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
}

template <typename T>
T norm(std::array<T, 3> x)
{
    using std::sqrt;

    return sqrt(norm2(x));
}

template <typename T>
std::array<T, 3> sub(std::array<T, 3> a, std::array<T, 3> b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

template <typename T>
std::array<T, 3> div(std::array<T, 3> a, T c)
{
    return {a[0] / c, a[1] / c, a[2] / c};
}

template <typename T>
std::array<T, 6> cart_to_kep(std::array<T, 3> x, std::array<T, 3> v, T mu)
{
    using std::acos;

    const auto h = cross(x, v);
    const auto e_v = sub(div(cross(v, h), mu), div(x, norm(x)));
    const auto n = std::array{-h[1], h[0], T(0)};

    auto nu = acos(dot(e_v, x) / (norm(e_v) * norm(x)));
    if (dot(x, v) < 0) {
        nu = 2 * acos(T(-1)) - nu;
    }

    const auto i = acos(h[2] / norm(h));

    const auto e = norm(e_v);

    auto Om = acos(n[0] / norm(n));
    if (n[1] < 0) {
        Om = 2 * acos(T(-1)) - Om;
    }

    auto om = acos(dot(n, e_v) / (norm(n) * norm(e_v)));
    if (e_v[2] < 0) {
        om = 2 * acos(T(-1)) - om;
    }

    const auto a = 1 / (2 / norm(x) - norm2(v) / mu);

    return {a, e, i, om, Om, nu};
}

template <typename T>
std::pair<std::array<T, 3>, std::array<T, 3>> kep_to_cart(std::array<T, 6> kep, T mu)
{
    using std::atan;
    using std::cos;
    using std::sin;
    using std::sqrt;
    using std::tan;

    auto [a, e, i, om, Om, nu] = kep;

    const auto E = 2 * atan(sqrt((1 - e) / (1 + e)) * tan(nu / 2));

    const auto n = sqrt(mu / (a * a * a));

    const std::array<T, 3> q = {a * (cos(E) - e), a * sqrt(1 - e * e) * sin(E), T(0)};
    const std::array<T, 3> vq
        = {-n * a * sin(E) / (1 - e * cos(E)), n * a * sqrt(1 - e * e) * cos(E) / (1 - e * cos(E)), T(0)};

    const std::array<T, 3> r1 = {cos(Om) * cos(om) - sin(Om) * cos(i) * sin(om),
                                 -cos(Om) * sin(om) - sin(Om) * cos(i) * cos(om), sin(Om) * sin(i)};
    const std::array<T, 3> r2 = {sin(Om) * cos(om) + cos(Om) * cos(i) * sin(om),
                                 -sin(Om) * sin(om) + cos(Om) * cos(i) * cos(om), -cos(Om) * sin(i)};
    const std::array<T, 3> r3 = {sin(i) * sin(om), sin(i) * cos(om), cos(i)};

    std::array<T, 3> x = {dot(r1, q), dot(r2, q), dot(r3, q)};
    std::array<T, 3> v = {dot(r1, vq), dot(r2, vq), dot(r3, vq)};

    return std::pair{x, v};
}

// 1-D array type of fixed size N.
template <typename T, std::size_t N>
using vNd = xt::xtensor_fixed<T, xt::xshape<N>>;

template <typename E1, typename E2, typename T>
vNd<T, 6> cart_to_kep(const E1 &x, const E2 &v, T mu)
{
    static_assert(std::is_same_v<typename E1::value_type, T>);
    static_assert(std::is_same_v<typename E2::value_type, T>);

    using std::acos;

    const auto h = xt::linalg::cross(x, v);
    const auto e_v = xt::linalg::cross(v, h) / mu - x / xt::linalg::norm(x);
    const vNd<T, 3> n = {-h[1], h[0], T(0)};

    auto nu = acos(xt::linalg::dot(e_v, x)[0] / (xt::linalg::norm(e_v) * xt::linalg::norm(x)));
    if (xt::linalg::dot(x, v)[0] < 0) {
        nu = 2 * acos(T(-1)) - nu;
    }

    const auto i = acos(h[2] / xt::linalg::norm(h));

    const auto e = xt::linalg::norm(e_v);

    auto Om = acos(n[0] / xt::linalg::norm(n));
    if (n[1] < 0) {
        Om = 2 * acos(T(-1)) - Om;
    }

    auto om = acos(xt::linalg::dot(n, e_v)[0] / (xt::linalg::norm(n) * xt::linalg::norm(e_v)));
    if (e_v[2] < 0) {
        om = 2 * acos(T(-1)) - om;
    }

    const auto a = 1 / (2 / xt::linalg::norm(x) - xt::linalg::dot(v, v)[0] / mu);

    return {a, e, i, om, Om, nu};
}

// Helpers to convert the list of Taylor coefficients as provided by the
// get_tc() member function of an adaptive integrator to the format used
// by taylor_add_jet(). This is needed to transition the unit tests of the
// Taylor derivatives away from taylor_add_jet().
// NOTE: this is basically a transposition from row-major to column-major.
template <typename T>
std::vector<T> tc_to_jet(const heyoka::taylor_adaptive<T> &);

template <typename T>
std::vector<T> tc_to_jet(const heyoka::taylor_adaptive_batch<T> &);

// Helper to compare the results of the computation of Taylor coefficients
// in scalar and batch integrations.
template <typename T>
void compare_batch_scalar(const std::vector<std::pair<heyoka::expression, heyoka::expression>> &, unsigned, bool, bool,
                          std::mt19937 &, float, float, T = T(1000.));

bool ir_contains(const auto &ta, const char *str)
{
    if (ta.get_compact_mode()) {
        return std::ranges::any_of(std::get<1>(ta.get_llvm_state()).get_ir(),
                                   [&](const auto &ir) { return boost::contains(ir, str); });
    } else {
        return boost::contains(std::get<0>(ta.get_llvm_state()).get_ir(), str);
    }
}

// Convert the finite value x of type T exactly to a rational.
template <typename T>
boost::multiprecision::cpp_rational to_rat(T);

// Check whether addition in the type T honours the rounding mode set via std::fesetround().
template <typename T>
bool add_honours_rounding();

// Check whether multiplication in the type T honours the rounding mode set via std::fesetround().
template <typename T>
bool mul_honours_rounding();

// Check whether the arithmetic of the type T honours the rounding mode, as required by the tests of the interval
// arithmetic primitives.
template <typename T>
bool ival_arith_supported();

// Fetch the rounding mode for the floating-point type T in the same way as heyoka's interval arithmetic does (see
// llvm_set_rounding_up()): on x86-64 with float/double, the rounding control field of the MXCSR register, otherwise the
// value returned by std::fegetround().
template <typename T>
int get_rounding();

// Restore the rounding mode r returned by get_rounding() for the floating-point type T.
template <typename T>
void restore_rounding(int);

// Set the rounding mode for the floating-point type T to rounding up, in the same way as get_rounding().
template <typename T>
void set_rounding_up();

// Set the rounding mode for the floating-point type T to rounding down, in the same way as get_rounding().
template <typename T>
void set_rounding_down();

// Generate a random value of type T approximately uniformly distributed in [lo, hi].
template <typename T>
T rand_uniform(std::mt19937 &, double, double);

// Generate a random value of type mppp::real with precision prec approximately uniformly distributed in [lo, hi].
mppp::real rand_uniform_real(std::mt19937 &, double, double, ::mpfr_prec_t);

// The largest finite value of the type T, as a rational.
template <typename T>
boost::multiprecision::cpp_rational max_rat();

// An interval with rational bounds.
struct rat_ival {
    boost::multiprecision::cpp_rational lo, hi;
};

// The product of the rational c and the interval x.
rat_ival ival_scale(const boost::multiprecision::cpp_rational &, const rat_ival &);

// The sum of the intervals x and y.
rat_ival ival_add(const rat_ival &, const rat_ival &);

// The binomial coefficient C(m, k), with k <= m.
boost::multiprecision::cpp_int exact_binomial(std::uint32_t, std::uint32_t);

} // namespace heyoka_test

#endif
