// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <cmath>
#include <initializer_list>
#include <limits>
#include <random>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <heyoka/detail/dfloat.hpp>
#include <heyoka/expression.hpp>
#include <heyoka/s11n.hpp>
#include <heyoka/taylor.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

static std::mt19937 rng;

const int ntrials = 100;

using namespace heyoka;
using namespace heyoka_test;

// NOTE: these tests are designed to check the increased time accuracy
// after the representation of the time coordinate was switched to
// double-length arithmetic.

TEST_CASE("scalar test")
{
    auto tester = [](auto fp_x) {
        using std::abs;
        using std::sin;

        using fp_t = decltype(fp_x);

        auto [x, v] = make_vars("x", "v");

        auto ta = taylor_adaptive<fp_t>({prime(x) = v, prime(v) = -x}, {0, 1}, kw::compact_mode = true);

        const auto final_time = fp_t(10000.);

        fp_t err = 0;

        std::uniform_real_distribution rdist(-1e-9, 1e-9);

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time(0);
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = v0;

            if (i % 2) {
                ta.propagate_until(final_time);
            } else {
                ta.propagate_for(final_time);
            }

            const auto exact = v0 * sin(final_time);
            err += abs((exact - ta.get_state()[0]) / exact);
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(1000)));

        // Backwards.
        err = 0;

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time(0);
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = v0;

            if (i % 2) {
                ta.propagate_until(-final_time);
            } else {
                ta.propagate_for(-final_time);
            }

            const auto exact = v0 * sin(-final_time);
            err += abs((exact - ta.get_state()[0]) / exact);
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(1000)));

        // Some testing for propagate_grid() too.
        err = 0;

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time(0);
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = v0;

            const auto grid = std::vector{fp_t{1.}, fp_t{10.}, final_time};

            ta.propagate_until(fp_t{1.});
            const auto out = std::get<5>(ta.propagate_grid(grid));

            for (auto j = 0u; j < 3u; ++j) {
                auto t = grid[j];

                const auto exact = v0 * sin(t);
                err += abs((exact - out[2u * j]) / exact);
            }
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(3000)));

        // Backwards.
        err = 0;

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time(0);
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = v0;

            const auto grid = std::vector{fp_t{-1.}, fp_t{-10.}, -final_time};

            ta.propagate_until(fp_t{-1.});
            const auto out = std::get<5>(ta.propagate_grid(grid));

            for (auto j = 0u; j < 3u; ++j) {
                auto t = grid[j];

                const auto exact = v0 * sin(t);
                err += abs((exact - out[2u * j]) / exact);
            }
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(3000)));
    };

    tuple_for_each(fixed_fp_types, [&tester](auto x) { tester(x); });
}

TEST_CASE("batch test")
{
    auto tester = [](auto fp_x) {
        using std::abs;
        using std::sin;

        using fp_t = decltype(fp_x);

        auto [x, v] = make_vars("x", "v");

        auto ta = taylor_adaptive_batch<fp_t>({prime(x) = v, prime(v) = -x}, {0, 0, 1, 1}, 2u, kw::compact_mode = true);

        auto final_time = std::vector{fp_t(10000.), fp_t(11000.)};

        fp_t err = 0;

        std::uniform_real_distribution rdist(-1e-9, 1e-9);

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));
            const auto v1 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time({fp_t(0), 0});
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = 0;
            ta.get_state_data()[2] = v0;
            ta.get_state_data()[3] = v1;

            if (i % 2) {
                ta.propagate_until(final_time);
            } else {
                ta.propagate_for(final_time);
            }

            const auto exact0 = v0 * sin(final_time[0]);
            const auto exact1 = v1 * sin(final_time[1]);

            err += abs((exact0 - ta.get_state()[0]) / exact0);
            err += abs((exact1 - ta.get_state()[1]) / exact1);
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(1000)));

        // Backwards.
        err = 0;

        final_time = std::vector{fp_t(-10000.), fp_t(-11000.)};

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));
            const auto v1 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time({fp_t(0), 0});
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = 0;
            ta.get_state_data()[2] = v0;
            ta.get_state_data()[3] = v1;

            if (i % 2) {
                ta.propagate_until(final_time);
            } else {
                ta.propagate_for(final_time);
            }

            const auto exact0 = v0 * sin(final_time[0]);
            const auto exact1 = v1 * sin(final_time[1]);

            err += abs((exact0 - ta.get_state()[0]) / exact0);
            err += abs((exact1 - ta.get_state()[1]) / exact1);
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(1000)));

        // Some testing for propagate_grid() too.
        err = 0;

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));
            const auto v1 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time({fp_t(0), 0});
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = 0;
            ta.get_state_data()[2] = v0;
            ta.get_state_data()[3] = v1;

            const auto grid = std::vector{fp_t{1.}, fp_t{2.}, fp_t{10.}, fp_t{20.}, fp_t(10000.), fp_t(11000.)};

            ta.propagate_until({fp_t{1.}, fp_t{2}});
            auto [cb, out] = ta.propagate_grid(grid);
            REQUIRE(!cb);

            for (auto j = 0u; j < 3u; ++j) {
                auto t0 = grid[2u * j];
                auto t1 = grid[2u * j + 1u];

                const auto exact0 = v0 * sin(t0);
                const auto exact1 = v1 * sin(t1);
                err += abs((exact0 - out[4u * j]) / exact0);
                err += abs((exact1 - out[4u * j + 1u]) / exact1);
            }
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(3000)));

        // Backwards.
        err = 0;

        for (auto i = 0; i < ntrials; ++i) {
            const auto v0 = fp_t(1) + static_cast<fp_t>(rdist(rng));
            const auto v1 = fp_t(1) + static_cast<fp_t>(rdist(rng));

            ta.set_time({fp_t(0), 0});
            ta.get_state_data()[0] = 0;
            ta.get_state_data()[1] = 0;
            ta.get_state_data()[2] = v0;
            ta.get_state_data()[3] = v1;

            const auto grid = std::vector{fp_t{-1.}, fp_t{-2.}, fp_t{-10.}, fp_t{-20.}, fp_t(-10000.), fp_t(-11000.)};

            ta.propagate_until({fp_t{-1.}, fp_t{-2}});
            auto [cb, out] = ta.propagate_grid(grid);
            REQUIRE(!cb);

            for (auto j = 0u; j < 3u; ++j) {
                auto t0 = grid[2u * j];
                auto t1 = grid[2u * j + 1u];

                const auto exact0 = v0 * sin(t0);
                const auto exact1 = v1 * sin(t1);
                err += abs((exact0 - out[4u * j]) / exact0);
                err += abs((exact1 - out[4u * j + 1u]) / exact1);
            }
        }

        REQUIRE(err / ntrials == approximately(fp_t(0), fp_t(3000)));
    };

    tuple_for_each(fixed_fp_types, [&tester](auto x) { tester(x); });
}

TEST_CASE("dfloat s11n")
{
    using df_t = detail::dfloat<double>;

    auto df = df_t(1.1) + df_t(1.3);

    std::stringstream ss;

    {
        boost::archive::binary_oarchive oa(ss);

        oa << df;
    }

    df = df_t(0.);

    {
        boost::archive::binary_iarchive ia(ss);

        ia >> df;
    }

    REQUIRE(df == df_t(1.1) + df_t(1.3));
}

TEST_CASE("dfloat add test")
{
    using std::abs;

    std::uniform_real_distribution<double> rdist(-1e3, 1e3);

    for (auto i = 0; i < ntrials * 100; ++i) {
        auto a_hi = rdist(rng);
        auto a_lo = rdist(rng);
        if (abs(a_hi) < abs(a_lo)) {
            std::swap(a_hi, a_lo);
        }

        auto b_hi = rdist(rng);
        auto b_lo = rdist(rng);
        if (abs(b_hi) < abs(b_lo)) {
            std::swap(b_hi, b_lo);
        }

        detail::dfloat<double> x(a_hi, a_lo), y(b_hi, b_lo);

        x = detail::normalise(x);
        y = detail::normalise(y);

        // Test commutativity.
        auto res1 = x + y;
        auto res2 = y + x;

        REQUIRE(res1.hi == res2.hi);
        REQUIRE(res1.lo == res2.lo);

        // Test smallness of the low part.
        REQUIRE(res1.hi == res1.hi + res1.lo);
    }
}

// Test the properties of the double-length addition documented in dfloat.hpp.
TEST_CASE("dfloat add properties")
{
    using rat_t = boost::multiprecision::cpp_rational;

    tuple_for_each(fixed_fp_types, [](auto x) {
        using fp_t = decltype(x);
        using df_t = detail::dfloat<fp_t>;
        using std::nextafter;

        constexpr auto digits = std::numeric_limits<fp_t>::digits;
        const auto eps = std::numeric_limits<fp_t>::epsilon();
        const auto inf = std::numeric_limits<fp_t>::infinity();

        std::uniform_int_distribution<int> idist(0, 7), edist(-digits - 6, digits + 6);

        // Generate a random value with a magnitude of about 2**e and random sign. Two thirds of the significands are
        // very close to a power of 2, in order to increase the chances of running into corner cases.
        const auto rand_fp = [&](int e) {
            const auto k = static_cast<fp_t>(idist(rng));

            fp_t ret = rand_uniform<fp_t>(rng, 1., 2.);
            if (const auto kind = idist(rng) % 3; kind == 1) {
                ret = 1 + k * eps;
            } else if (kind == 2) {
                ret = 2 - k * eps;
            }

            for (; e > 0; --e) {
                ret *= 2;
            }
            for (; e < 0; ++e) {
                ret /= 2;
            }

            return (idist(rng) % 2 == 0) ? ret : -ret;
        };

        // Generate a random normalised double-length value with a magnitude of about 2**e.
        const auto rand_df = [&](int e) {
            const auto hi = rand_fp(e);
            const auto lo = (idist(rng) == 0) ? fp_t(0) : rand_fp(e - digits - 1 - idist(rng));

            return detail::normalise(df_t(hi, lo));
        };

        const auto to_exact = [](const df_t &d) -> rat_t { return to_rat(d.hi) + to_rat(d.lo); };

        // 4*u**2, which is larger than the bound 3*u**2 / (1 - 4*u) on the relative error of the addition.
        const rat_t max_err = to_rat(eps) * to_rat(eps);

        for (auto i = 0; i < ntrials * 100; ++i) {
            const auto a = rand_df(0);

            // Generate b in different ways: a random value, values leading to cancellation, and the exact opposite of
            // a.
            auto b = rand_df(edist(rng));
            switch (idist(rng)) {
                case 0:
                    b = detail::normalise(df_t(-a.hi, rand_fp(-digits - 1 - idist(rng))));
                    break;
                case 1:
                    b = detail::normalise(df_t(-a.hi, nextafter(-a.lo, inf)));
                    break;
                case 2:
                    b = df_t(-a.hi, -a.lo);
                    break;
                default:
                    break;
            }

            // Sign, zero, normalisation and relative error.
            const auto res = a + b;
            const rat_t exact = to_exact(a) + to_exact(b);
            REQUIRE(static_cast<int>(res.hi > 0) - static_cast<int>(res.hi < 0) == exact.sign());
            REQUIRE((res.hi == 0 && res.lo == 0) == (exact == 0));
            REQUIRE(res.hi == res.hi + res.lo);
            REQUIRE(abs(to_exact(res) - exact) <= max_err * abs(exact));

            // Monotonicity if one operand is single-length, varying either the single-length operand or the
            // double-length one. c is a double-length value slightly larger than b.
            const auto f = b.hi;
            const auto g = nextafter(f, inf);
            REQUIRE(!(a + g < a + f));
            REQUIRE(!(a - f < a - g));
            REQUIRE(!(g - a < f - a));

            const auto c = (b.lo == 0) ? b : detail::normalise(df_t(b.hi, nextafter(b.lo, inf)));
            REQUIRE(!(c < b));
            REQUIRE(!(c + a.hi < b + a.hi));
            REQUIRE(!(c - a.hi < b - a.hi));
            REQUIRE(!(a.hi - b < a.hi - c));
        }
    });

    // An example showing that the addition of two double-length values is not monotone, not even in the hi part of the
    // result.
    using df_t = detail::dfloat<double>;

    const df_t a(0x1p52, 0.375 - 0x1p-54), b(-(0x1p53 - 1) / 4, 0.125 - 0x1p-56), c(-(0x1p53 - 2) / 4, -0.125);
    REQUIRE(b < c);
    REQUIRE((a + c).hi < (a + b).hi);
}
