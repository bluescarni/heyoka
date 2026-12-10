// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <random>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <boost/algorithm/string/predicate.hpp>
#include <boost/math/constants/constants.hpp>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/views/xview.hpp>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <heyoka/callable.hpp>
#include <heyoka/detail/div.hpp>
#include <heyoka/detail/sub.hpp>
#include <heyoka/events.hpp>
#include <heyoka/exceptions.hpp>
#include <heyoka/expression.hpp>
#include <heyoka/func.hpp>
#include <heyoka/kw.hpp>
#include <heyoka/llvm_state.hpp>
#include <heyoka/math/pow.hpp>
#include <heyoka/math/prod.hpp>
#include <heyoka/math/sin.hpp>
#include <heyoka/math/sum.hpp>
#include <heyoka/math/time.hpp>
#include <heyoka/model/nbody.hpp>
#include <heyoka/model/pendulum.hpp>
#include <heyoka/number.hpp>
#include <heyoka/s11n.hpp>
#include <heyoka/step_callback.hpp>
#include <heyoka/taylor.hpp>

#include "catch.hpp"
#include "test_utils.hpp"

std::mt19937 rng;

using namespace heyoka;
using namespace heyoka_test;

template <typename Out, typename P, typename T>
auto &horner_eval(Out &ret, const P &p, int order, const T &eval)
{
    ret = xt::view(p, xt::all(), order);

    for (--order; order >= 0; --order) {
        ret = xt::view(p, xt::all(), order) + ret * eval;
    }

    return ret;
}

TEST_CASE("dc copy")
{
    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, std::vector<double>(2u, 0.)};

    auto ta2 = ta;

    for (unsigned i = 2; i < ta.get_decomposition().size() - 2u; ++i) {
        REQUIRE(std::get<func>(ta.get_decomposition()[i].first.value()).get_ptr()
                == std::get<func>(ta2.get_decomposition()[i].first.value()).get_ptr());
    }
}

TEST_CASE("batch init outcome")
{
    auto [x, v] = make_vars("x", "v");

    auto ta
        = taylor_adaptive_batch<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, std::vector<double>(46u, 0.), 23u};

    REQUIRE(ta.get_step_res().size() == 23u);
    REQUIRE(ta.get_propagate_res().size() == 23u);

    REQUIRE(std::all_of(ta.get_step_res().begin(), ta.get_step_res().end(), [](const auto &t) {
        auto [oc, h] = t;
        return oc == taylor_outcome::success && h == 0.;
    }));
    REQUIRE(std::all_of(ta.get_propagate_res().begin(), ta.get_propagate_res().end(), [](const auto &t) {
        auto [oc, min_h, max_h, steps] = t;
        return oc == taylor_outcome::success && min_h == 0. && max_h == 0. && steps == 0u;
    }));
}

TEST_CASE("state pars range")
{
    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -par[0] * sin(x)}, {1.1, 2.2}, kw::pars = {3.3}};

    REQUIRE(std::ranges::equal(ta.get_state(), ta.get_state_range()));
    REQUIRE(std::ranges::equal(ta.get_pars(), ta.get_pars_range()));

    std::ranges::copy(std::vector{4.4, 5.5}, ta.get_state_range().begin());
    REQUIRE(std::ranges::equal(ta.get_state(), std::vector{4.4, 5.5}));

    std::ranges::copy(std::vector{6.6}, ta.get_pars_range().begin());
    REQUIRE(std::ranges::equal(ta.get_pars(), std::vector{6.6}));
}

TEST_CASE("propagate grid scalar")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({}), std::invalid_argument,
        Message("Cannot invoke propagate_grid() in an adaptive Taylor integrator if the time grid is empty"));

    ta.set_time(std::numeric_limits<double>::infinity());

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({0.}), std::invalid_argument,
        Message("Cannot invoke propagate_grid() in an adaptive Taylor integrator if the current time is not finite"));

    ta.set_time(0.);

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({std::numeric_limits<double>::infinity()}), std::invalid_argument,
        Message("A non-finite time value was passed to propagate_grid() in an adaptive Taylor integrator"));

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({1., std::numeric_limits<double>::infinity()}), std::invalid_argument,
        Message("A non-finite time value was passed to propagate_grid() in an adaptive Taylor integrator"));

    REQUIRE_THROWS_MATCHES(ta.propagate_grid({1., 2., 1.}), std::invalid_argument,
                           Message("An invalid time grid was passed to propagate_grid() in an adaptive Taylor "
                                   "integrator: the grid is not monotonic"));

    REQUIRE_THROWS_MATCHES(ta.propagate_grid({-1., -2., 1.}), std::invalid_argument,
                           Message("An invalid time grid was passed to propagate_grid() in an adaptive Taylor "
                                   "integrator: the grid is not monotonic"));

    REQUIRE_THROWS_MATCHES(ta.propagate_grid({0., 0., 1.}), std::invalid_argument,
                           Message("An invalid time grid was passed to propagate_grid() in an adaptive Taylor "
                                   "integrator: two consecutive grid values are too close to each other"));
    REQUIRE_THROWS_MATCHES(ta.propagate_grid({0., 1., 1.}), std::invalid_argument,
                           Message("An invalid time grid was passed to propagate_grid() in an adaptive Taylor "
                                   "integrator: two consecutive grid values are too close to each other"));
    REQUIRE_THROWS_MATCHES(ta.propagate_grid({0., 1., 2., 2.}), std::invalid_argument,
                           Message("An invalid time grid was passed to propagate_grid() in an adaptive Taylor "
                                   "integrator: two consecutive grid values are too close to each other"));
    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({1.}), std::invalid_argument,
        Message("When invoking propagate_grid(), the first element of the time grid "
                "must match the current time coordinate - however, the first element of the time grid has a "
                "value of 1, while the current time coordinate is 0"));

    // Set an infinity in the state.
    ta.get_state_data()[0] = std::numeric_limits<double>::infinity();

    auto out = ta.propagate_grid({ta.get_time(), .2});
    REQUIRE(std::get<0>(out) == taylor_outcome::err_nf_state);
    REQUIRE(std::get<5>(out).empty());

    // Reset the integrator.
    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

    // Propagate to the initial time.
    out = ta.propagate_grid({0.});
    REQUIRE(std::get<0>(out) == taylor_outcome::time_limit);
    REQUIRE(std::get<1>(out) == std::numeric_limits<double>::infinity());
    REQUIRE(std::get<2>(out) == 0);
    REQUIRE(std::get<3>(out) == 0u);
    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out) == std::vector{0.05, 0.025});
    REQUIRE(ta.get_time() == 0.);

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({2., std::numeric_limits<double>::infinity()}), std::invalid_argument,
        Message("A non-finite time value was passed to propagate_grid() in an adaptive Taylor integrator"));

    // Switch to the harmonic oscillator.
    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -x}, {0., 1.}};

    // Integrate forward over a dense grid from 0 to 10.
    std::vector<double> grid;
    for (auto i = 0u; i < 1000u; ++i) {
        grid.push_back(i / 100.);
    }
    out = ta.propagate_grid(grid);

    REQUIRE(std::get<0>(out) == taylor_outcome::time_limit);
    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out).size() == 2000u);
    REQUIRE(ta.get_time() == grid.back());

    for (auto i = 0u; i < 1000u; ++i) {
        REQUIRE(std::get<5>(out)[2u * i] == approximately(std::sin(grid[i]), 10000.));
        REQUIRE(std::get<5>(out)[2u * i + 1u] == approximately(std::cos(grid[i]), 10000.));
    }

    // Do the same backwards.
    ta.set_time(10.);
    ta.get_state_data()[0] = std::sin(10.);
    ta.get_state_data()[1] = std::cos(10.);
    grid.push_back(10.);
    std::reverse(grid.begin(), grid.end());

    out = ta.propagate_grid(grid);

    REQUIRE(std::get<0>(out) == taylor_outcome::time_limit);
    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out).size() == grid.size() * 2u);
    REQUIRE(ta.get_time() == grid.back());

    for (auto i = 0u; i < grid.size(); ++i) {
        REQUIRE(std::get<5>(out)[2u * i] == approximately(std::sin(grid[i]), 10000.));
        REQUIRE(std::get<5>(out)[2u * i + 1u] == approximately(std::cos(grid[i]), 10000.));
    }

    // Random testing.
    grid.resize(1000u);
    ta.set_time(0.);
    ta.get_state_data()[0] = 0.;
    ta.get_state_data()[1] = 1.;

    std::uniform_real_distribution<double> rdist(0., .1);
    grid[0] = 0;
    for (auto i = 1u; i < 1000u; ++i) {
        grid[i] = grid[i - 1u] + rdist(rng);
    }

    out = ta.propagate_grid(grid);

    REQUIRE(std::get<0>(out) == taylor_outcome::time_limit);
    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out).size() == 2000u);
    REQUIRE(ta.get_time() == grid.back());

    for (auto i = 0u; i < 1000u; ++i) {
        REQUIRE(std::get<5>(out)[2u * i] == approximately(std::sin(grid[i]), 100000.));
        REQUIRE(std::get<5>(out)[2u * i + 1u] == approximately(std::cos(grid[i]), 100000.));
    }

    // Do it also backwards.
    ta.set_time(0.);
    ta.get_state_data()[0] = 0.;
    ta.get_state_data()[1] = 1.;

    rdist = std::uniform_real_distribution<double>(-.1, 0.);
    grid[0] = 0;
    for (auto i = 1u; i < 1000u; ++i) {
        grid[i] = grid[i - 1u] + rdist(rng);
    }

    out = ta.propagate_grid(grid);

    REQUIRE(std::get<0>(out) == taylor_outcome::time_limit);
    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out).size() == 2000u);
    REQUIRE(ta.get_time() == grid.back());

    for (auto i = 0u; i < 1000u; ++i) {
        REQUIRE(std::get<5>(out)[2u * i] == approximately(std::sin(grid[i]), 100000.));
        REQUIRE(std::get<5>(out)[2u * i + 1u] == approximately(std::cos(grid[i]), 100000.));
    }

    // A test with a sparse grid.
    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -x}, {0., 1.}};

    out = ta.propagate_grid({0., 0.1, 10., 100.});

    REQUIRE(!std::get<4>(out));
    REQUIRE(std::get<5>(out).size() == 8u);
    REQUIRE(ta.get_time() == 100.);
    REQUIRE(std::get<5>(out)[0] == approximately(std::sin(.0), 100.));
    REQUIRE(std::get<5>(out)[1] == approximately(std::cos(.0), 100.));
    REQUIRE(std::get<5>(out)[2] == approximately(std::sin(.1), 100.));
    REQUIRE(std::get<5>(out)[3] == approximately(std::cos(.1), 100.));
    REQUIRE(std::get<5>(out)[4] == approximately(std::sin(10.), 100.));
    REQUIRE(std::get<5>(out)[5] == approximately(std::cos(10.), 100.));
    REQUIRE(std::get<5>(out)[6] == approximately(std::sin(100.), 1000.));
    REQUIRE(std::get<5>(out)[7] == approximately(std::cos(100.), 1000.));

    // A case in which we have a callback which never stops and a terminal event
    // which triggers.
    ta = taylor_adaptive<double>{
        {prime(x) = v, prime(v) = -x},
        {0., 1.},
        kw::t_events = {t_event<double>(v - .1, kw::callback = [](taylor_adaptive<double> &, int) { return false; })}};
    out = ta.propagate_grid({0., 10.}, kw::callback = [](const auto &) { return true; });
    REQUIRE(std::get<0>(out) == taylor_outcome{-1});
    REQUIRE(std::get<4>(out));

    // Callback attempting the change the time coordinate.
    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -x}, {0., 1.}};
    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid(
            {0., 10.}, kw::callback =
                           [](auto &tint) {
                               tint.set_time(std::numeric_limits<double>::quiet_NaN());

                               return true;
                           }),
        std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));
}

TEST_CASE("streaming op")
{
    auto tester = [](auto fp_x) {
        using fp_t = decltype(fp_x);

        auto sys = model::nbody(2, kw::masses = {1., 0.});

        std::ostringstream oss;

        {
            auto tad = taylor_adaptive<fp_t>{sys, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0}};

            oss << tad;

            REQUIRE(!oss.str().empty());
            REQUIRE(!boost::algorithm::contains(oss.str(), "events"));
            REQUIRE(boost::algorithm::contains(oss.str(), "High accuracy"));
            REQUIRE(boost::algorithm::contains(oss.str(), "Compact mode"));

            oss.str("");
        }

        using t_ev_t = t_event<fp_t>;
        using nt_ev_t = nt_event<fp_t>;

        {
            auto tad
                = taylor_adaptive<fp_t>{sys, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0}, kw::t_events = {t_ev_t("x_0"_var)}};

            oss << tad;

            REQUIRE(!oss.str().empty());
            REQUIRE(boost::algorithm::contains(oss.str(), "N of terminal events"));
            REQUIRE(boost::algorithm::contains(oss.str(), ": 1"));
            REQUIRE(!boost::algorithm::contains(oss.str(), "N of non-terminal events"));

            oss.str("");
        }

        {
            auto tad = taylor_adaptive<fp_t>{sys,
                                             {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0},
                                             kw::nt_events
                                             = {nt_ev_t("x_0"_var, [](taylor_adaptive<fp_t> &, fp_t, int) {})}};

            oss << tad;

            REQUIRE(!oss.str().empty());
            REQUIRE(!boost::algorithm::contains(oss.str(), "N of terminal events"));
            REQUIRE(boost::algorithm::contains(oss.str(), ": 1"));
            REQUIRE(boost::algorithm::contains(oss.str(), "N of non-terminal events"));

            oss.str("");
        }

        {
            auto tad = taylor_adaptive<fp_t>{sys,
                                             {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0},
                                             kw::t_events = {t_ev_t("x_0"_var)},
                                             kw::nt_events
                                             = {nt_ev_t("x_0"_var, [](taylor_adaptive<fp_t> &, fp_t, int) {})}};

            oss << tad;

            REQUIRE(!oss.str().empty());
            REQUIRE(boost::algorithm::contains(oss.str(), "N of terminal events"));
            REQUIRE(boost::algorithm::contains(oss.str(), ": 1"));
            REQUIRE(boost::algorithm::contains(oss.str(), "N of non-terminal events"));

            oss.str("");
        }

        {
            auto [x, y] = make_vars("x", "y");

            auto tad = taylor_adaptive<fp_t>{{prime(x) = y + par[0], prime(y) = y * x + par[1]}, {0, 0}};

            oss << tad;

            REQUIRE(boost::algorithm::contains(oss.str(), "Parameters"));
        }
    };

    tuple_for_each(fixed_fp_types, tester);
}

TEST_CASE("param scalar")
{
    using std::sqrt;
    const auto pi = boost::math::constants::pi<double>();

    const auto init_state = std::vector<double>{0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0};

    auto tad = taylor_adaptive<double>{model::nbody(2, kw::masses = {par[0]}), init_state, kw::tol = 1e-18};

    REQUIRE(tad.get_pars().size() == 1u);

    // Set the central mass to 1.
    tad.get_pars_data()[0] = 1.;

    tad.propagate_for(2 * pi);

    REQUIRE(tad.get_state()[0] == approximately(0.));
    REQUIRE(tad.get_state()[1] == approximately(0.));
    REQUIRE(tad.get_state()[2] == approximately(0.));
    REQUIRE(tad.get_state()[3] == approximately(0.));
    REQUIRE(tad.get_state()[4] == approximately(0.));
    REQUIRE(tad.get_state()[5] == approximately(0.));
    REQUIRE(tad.get_state()[6] == approximately(1.));
    REQUIRE(tad.get_state()[7] == approximately(0.));
    REQUIRE(tad.get_state()[8] == approximately(0.));
    REQUIRE(tad.get_state()[9] == approximately(0.));
    REQUIRE(tad.get_state()[10] == approximately(1.));
    REQUIRE(tad.get_state()[11] == approximately(0.));

    // Set the central mass to 8
    tad.get_pars_data()[0] = 8.;
    // Set the initial speed so that the orbit stays circular.
    std::copy(init_state.begin(), init_state.end(), tad.get_state_data());
    tad.get_state_data()[10] = sqrt(8.);

    tad.propagate_for(2 * pi * sqrt(1 / 8.));

    REQUIRE(tad.get_state()[0] == approximately(0.));
    REQUIRE(tad.get_state()[1] == approximately(0.));
    REQUIRE(tad.get_state()[2] == approximately(0.));
    REQUIRE(tad.get_state()[3] == approximately(0.));
    REQUIRE(tad.get_state()[4] == approximately(0.));
    REQUIRE(tad.get_state()[5] == approximately(0.));
    REQUIRE(tad.get_state()[6] == approximately(1.));
    REQUIRE(tad.get_state()[7] == approximately(0.));
    REQUIRE(tad.get_state()[8] == approximately(0.));
    REQUIRE(tad.get_state()[9] == approximately(0.));
    REQUIRE(tad.get_state()[10] == approximately(sqrt(8.)));
    REQUIRE(tad.get_state()[11] == approximately(0.));
}

TEST_CASE("param batch")
{
    using std::cbrt;
    using std::sqrt;
    const auto pi = boost::math::constants::pi<double>();

    auto a0 = 1.;
    auto v0 = 1.;
    auto a1 = cbrt(2);
    auto v1 = sqrt(2 / a1);

    auto init_state = std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, a0, a1, 0, 0, 0, 0, 0, 0, v0, v1, 0, 0};

    auto tad = taylor_adaptive_batch<double>{model::nbody(2, kw::masses = {par[0]}), init_state, 2, kw::tol = 1e-18};

    REQUIRE(tad.get_pars().size() == 2u);

    // Set the central masses to 1 and 2.
    tad.get_pars_data()[0] = 1.;
    tad.get_pars_data()[1] = 2.;

    tad.propagate_for({2 * pi, 2 * pi});

    REQUIRE(tad.get_state()[0] == approximately(0.));
    REQUIRE(tad.get_state()[2] == approximately(0.));
    REQUIRE(tad.get_state()[4] == approximately(0.));
    REQUIRE(tad.get_state()[6] == approximately(0.));
    REQUIRE(tad.get_state()[8] == approximately(0.));
    REQUIRE(tad.get_state()[10] == approximately(0.));
    REQUIRE(tad.get_state()[12] == approximately(a0));
    REQUIRE(tad.get_state()[14] == approximately(0.));
    REQUIRE(tad.get_state()[16] == approximately(0.));
    REQUIRE(tad.get_state()[18] == approximately(0.));
    REQUIRE(tad.get_state()[20] == approximately(v0));
    REQUIRE(tad.get_state()[22] == approximately(0.));

    REQUIRE(tad.get_state()[0 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[2 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[4 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[6 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[8 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[10 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[12 + 1] == approximately(a1));
    REQUIRE(tad.get_state()[14 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[16 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[18 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[20 + 1] == approximately(v1));
    REQUIRE(tad.get_state()[22 + 1] == approximately(0.));

    // Flip around.
    init_state = std::vector<double>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, a1, a0, 0, 0, 0, 0, 0, 0, v1, v0, 0, 0};
    std::copy(init_state.begin(), init_state.end(), tad.get_state_data());
    tad.get_pars_data()[0] = 2.;
    tad.get_pars_data()[1] = 1.;

    tad.propagate_for({2 * pi, 2 * pi});

    REQUIRE(tad.get_state()[0] == approximately(0.));
    REQUIRE(tad.get_state()[2] == approximately(0.));
    REQUIRE(tad.get_state()[4] == approximately(0.));
    REQUIRE(tad.get_state()[6] == approximately(0.));
    REQUIRE(tad.get_state()[8] == approximately(0.));
    REQUIRE(tad.get_state()[10] == approximately(0.));
    REQUIRE(tad.get_state()[12] == approximately(a1));
    REQUIRE(tad.get_state()[14] == approximately(0.));
    REQUIRE(tad.get_state()[16] == approximately(0.));
    REQUIRE(tad.get_state()[18] == approximately(0.));
    REQUIRE(tad.get_state()[20] == approximately(v1));
    REQUIRE(tad.get_state()[22] == approximately(0.));

    REQUIRE(tad.get_state()[0 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[2 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[4 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[6 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[8 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[10 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[12 + 1] == approximately(a0));
    REQUIRE(tad.get_state()[14 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[16 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[18 + 1] == approximately(0.));
    REQUIRE(tad.get_state()[20 + 1] == approximately(v0));
    REQUIRE(tad.get_state()[22 + 1] == approximately(0.));
}

// Make sure the last timestep is properly recorded when using the
// step/propagate functions.
TEST_CASE("last h")
{
    auto [x, v] = make_vars("x", "v");

    // Scalar test.
    {
        auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

        REQUIRE(ta.get_last_h() == 0.);
        auto lh = ta.get_last_h();

        ta.step();

        REQUIRE(ta.get_last_h() != 0.);
        lh = ta.get_last_h();

        ta.step(1e-4);

        REQUIRE(ta.get_last_h() != lh);
        lh = ta.get_last_h();

        ta.step_backward();

        REQUIRE(ta.get_last_h() != lh);
        lh = ta.get_last_h();

        ta.propagate_for(1.23);
        REQUIRE(ta.get_last_h() != lh);
        lh = ta.get_last_h();

        ta.propagate_until(0.);
        REQUIRE(ta.get_last_h() != lh);
    }

    // Batch test.
    for (auto batch_size : {1u, 4u, 5u}) {
        std::vector<double> init_state;
        for (auto i = 0u; i < batch_size; ++i) {
            init_state.push_back(0.05 + i / 100.);
        }
        for (auto i = 0u; i < batch_size; ++i) {
            init_state.push_back(0.025 + i / 1000.);
        }

        auto ta = taylor_adaptive_batch<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, init_state, batch_size};

        REQUIRE(std::all_of(ta.get_last_h().begin(), ta.get_last_h().end(), [](auto val) { return val == 0.; }));
        auto lh = ta.get_last_h();

        ta.step();
        REQUIRE(std::all_of(ta.get_last_h().begin(), ta.get_last_h().end(), [](auto val) { return val != 0.; }));
        lh = ta.get_last_h();

        ta.step(std::vector<double>(batch_size, 1e-4));
        for (auto i = 0u; i < batch_size; ++i) {
            REQUIRE(lh[i] != ta.get_last_h()[i]);
        }
    }
}

TEST_CASE("dense output")
{
    auto [x, v] = make_vars("x", "v");

    // Scalar test.
    for (auto opt_level : {0u, 1u, 2u, 3u}) {
        for (auto cm : {false, true}) {
            for (auto ha : {false, true}) {
                auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                                  {0.05, 0.025},
                                                  kw::high_accuracy = ha,
                                                  kw::compact_mode = cm,
                                                  kw::opt_level = opt_level};

                auto d_out = xt::adapt(ta.get_d_output());

                // Take a first step.
                ta.step(true);

                // The d_out at t = 0 must be the same
                // as the IC.
                ta.update_d_output(0);
                REQUIRE(d_out[0] == approximately(0.05, 100.));
                REQUIRE(d_out[1] == approximately(0.025, 100.));

                // The d_out at the end of the timestep must be
                // equal to the current state.
                ta.update_d_output(ta.get_time());
                REQUIRE(d_out[0] == approximately(ta.get_state()[0], 100.));
                REQUIRE(d_out[1] == approximately(ta.get_state()[1], 100.));

                // Store the state at the end of the first step.
                auto old_state1 = ta.get_state();

                // Take a second step.
                ta.step(true);

                // The d_out at the beginning of the timestep
                // must be equal to the state at the end of the
                // previous timestep.
                ta.update_d_output(ta.get_time() - ta.get_last_h());
                REQUIRE(d_out[0] == approximately(old_state1[0], 100.));
                REQUIRE(d_out[1] == approximately(old_state1[1], 100.));

                // The d_out at the end of the timestep must be
                // equal to the current state.
                ta.update_d_output(ta.get_time());
                REQUIRE(d_out[0] == approximately(ta.get_state()[0], 100.));
                REQUIRE(d_out[1] == approximately(ta.get_state()[1], 100.));

                // Store the state at the end of the second timestep.
                auto old_state2 = ta.get_state();

                // Take a third timestep.
                ta.step(true);

                // The d_out at the beginning of the timestep
                // must be equal to the state at the end of the
                // previous timestep.
                ta.update_d_output(ta.get_time() - ta.get_last_h());
                REQUIRE(d_out[0] == approximately(old_state2[0], 100.));
                REQUIRE(d_out[1] == approximately(old_state2[1], 100.));

                // The d_out at the end of the timestep must be
                // equal to the current state.
                ta.update_d_output(ta.get_time());
                REQUIRE(d_out[0] == approximately(ta.get_state()[0], 100.));
                REQUIRE(d_out[1] == approximately(ta.get_state()[1], 100.));

                // Do it a few more times.
                for (auto i = 0; i < 100; ++i) {
                    old_state2 = ta.get_state();

                    auto [oc, _] = ta.step(true);

                    REQUIRE(oc == taylor_outcome::success);

                    ta.update_d_output(-ta.get_last_h(), true);
                    REQUIRE(d_out[0] == approximately(old_state2[0], 1000.));
                    REQUIRE(d_out[1] == approximately(old_state2[1], 1000.));

                    ta.update_d_output(0., true);
                    REQUIRE(d_out[0] == approximately(ta.get_state()[0], 1000.));
                    REQUIRE(d_out[1] == approximately(ta.get_state()[1], 1000.));
                }
            }
        }
    }

    // Batch test.
    for (auto batch_size : {1u, 4u, 5u}) {
        for (auto opt_level : {0u, 1u, 2u, 3u}) {
            for (auto cm : {false, true}) {
                for (auto ha : {false, true}) {
                    std::vector<double> init_state;
                    for (auto i = 0u; i < batch_size; ++i) {
                        init_state.push_back(0.05 + i / 100.);
                    }
                    for (auto i = 0u; i < batch_size; ++i) {
                        init_state.push_back(0.025 + i / 1000.);
                    }

                    auto ta = taylor_adaptive_batch<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                                            init_state,
                                                            batch_size,
                                                            kw::high_accuracy = ha,
                                                            kw::compact_mode = cm,
                                                            kw::opt_level = opt_level};

                    auto sa = xt::adapt(ta.get_state_data(), {2u, batch_size});
                    auto isa = xt::adapt(init_state.data(), {2u, batch_size});
                    auto coa = xt::adapt(ta.get_d_output(), {2u, batch_size});

                    ta.step(true);

                    ta.update_d_output(std::vector<double>(batch_size, 0.));
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(isa(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(isa(1u, i), 100.));
                    }

                    ta.update_d_output(0.);
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(isa(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(isa(1u, i), 100.));
                    }

                    auto ta_copy = ta;
                    ta.update_d_output(0.1);
                    ta_copy.update_d_output(std::vector<double>(batch_size, 0.1));
                    REQUIRE(ta.get_d_output() == ta_copy.get_d_output());

                    ta.update_d_output(ta.get_time());
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(sa(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(sa(1u, i), 100.));
                    }

                    auto old_state1 = ta.get_state();
                    auto ost1a = xt::adapt(old_state1, {2u, batch_size});
                    auto old_time1 = ta.get_time();

                    ta.step(true);

                    ta.update_d_output(old_time1);
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(ost1a(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(ost1a(1u, i), 100.));
                    }

                    ta.update_d_output(ta.get_time());
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(sa(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(sa(1u, i), 100.));
                    }

                    auto old_state2 = ta.get_state();
                    auto ost2a = xt::adapt(old_state2, {2u, batch_size});
                    auto old_time2 = ta.get_time();

                    ta.step(true);

                    ta.update_d_output(old_time2);
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(ost2a(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(ost2a(1u, i), 100.));
                    }

                    ta.update_d_output(ta.get_time());
                    for (auto i = 0u; i < batch_size; ++i) {
                        REQUIRE(coa(0u, i) == approximately(sa(0u, i), 100.));
                        REQUIRE(coa(1u, i) == approximately(sa(1u, i), 100.));
                    }

                    for (auto _ = 0; _ < 100; ++_) {
                        auto old_state = ta.get_state();
                        auto osta = xt::adapt(old_state, {2u, batch_size});
                        auto old_time = ta.get_time();

                        ta.step(true);

                        auto neg_last_h = ta.get_last_h();
                        for (auto &tmp : neg_last_h) {
                            tmp = -tmp;
                        }

                        ta.update_d_output(neg_last_h, true);
                        for (auto i = 0u; i < batch_size; ++i) {
                            REQUIRE(coa(0u, i) == approximately(osta(0u, i), 1000.));
                            REQUIRE(coa(1u, i) == approximately(osta(1u, i), 1000.));
                        }

                        std::vector<double> zero_vec(batch_size, 0.);

                        ta.update_d_output(zero_vec, true);
                        for (auto i = 0u; i < batch_size; ++i) {
                            REQUIRE(coa(0u, i) == approximately(sa(0u, i), 1000.));
                            REQUIRE(coa(1u, i) == approximately(sa(1u, i), 1000.));
                        }

                        ta.update_d_output(0., true);
                        for (auto i = 0u; i < batch_size; ++i) {
                            REQUIRE(coa(0u, i) == approximately(sa(0u, i), 1000.));
                            REQUIRE(coa(1u, i) == approximately(sa(1u, i), 1000.));
                        }

                        ta_copy = ta;
                        ta.update_d_output(0.1, true);
                        ta_copy.update_d_output(std::vector<double>(batch_size, 0.1), true);
                        REQUIRE(ta.get_d_output() == ta_copy.get_d_output());
                    }

                    using Catch::Matchers::Message;

                    REQUIRE_THROWS_MATCHES(
                        ta.update_d_output(std::vector<double>{}), std::invalid_argument,
                        Message("Invalid number of time coordinates specified for the dense output in a Taylor "
                                "integrator in batch "
                                "mode: the batch size is "
                                + std::to_string(batch_size) + ", but the number of time coordinates is 0"));
                    REQUIRE_THROWS_MATCHES(
                        ta.update_d_output(std::vector<double>(123u)), std::invalid_argument,
                        Message("Invalid number of time coordinates specified for the dense output in a Taylor "
                                "integrator in batch "
                                "mode: the batch size is "
                                + std::to_string(batch_size) + ", but the number of time coordinates is 123"));
                }
            }
        }
    }
}

TEST_CASE("taylor tc basic")
{
    // Scalar test.
    for (auto opt_level : {0u, 1u, 2u, 3u}) {
        for (auto cm : {false, true}) {
            for (auto ha : {false, true}) {
                auto [x, v] = make_vars("x", "v");

                auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                                  {0.05, 0.025},
                                                  kw::high_accuracy = ha,
                                                  kw::compact_mode = cm,
                                                  kw::opt_level = opt_level};

                REQUIRE(ta.get_tc().size() == 2u * (ta.get_order() + 1u));

                auto tca = xt::adapt(ta.get_tc().data(), {2u, ta.get_order() + 1u});

                auto [oc, h] = ta.step(true);

                auto ret = xt::eval(xt::zeros<double>({2}));

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), 0);
                REQUIRE(ret[0] == approximately(0.05, 10.));
                REQUIRE(ret[1] == approximately(0.025, 10.));

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), h);
                REQUIRE(ret[0] == approximately(ta.get_state()[0], 10.));
                REQUIRE(ret[1] == approximately(ta.get_state()[1], 10.));

                auto old_state = ta.get_state();

                std::tie(oc, h) = ta.step_backward(true);

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), 0);
                REQUIRE(ret[0] == approximately(old_state[0], 10.));
                REQUIRE(ret[1] == approximately(old_state[1], 10.));

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), h);
                REQUIRE(ret[0] == approximately(ta.get_state()[0], 10.));
                REQUIRE(ret[1] == approximately(ta.get_state()[1], 10.));

                old_state = ta.get_state();

                std::tie(oc, h) = ta.step(1e-3, true);

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), 0);
                REQUIRE(ret[0] == approximately(old_state[0], 10.));
                REQUIRE(ret[1] == approximately(old_state[1], 10.));

                horner_eval(ret, tca, static_cast<int>(ta.get_order()), h);
                REQUIRE(ret[0] == approximately(ta.get_state()[0], 10.));
                REQUIRE(ret[1] == approximately(ta.get_state()[1], 10.));
            }
        }
    }

    // Batch test.
    for (auto batch_size : {1u, 4u, 5u}) {
        for (auto opt_level : {0u, 1u, 2u, 3u}) {
            for (auto cm : {false, true}) {
                for (auto ha : {false, true}) {
                    auto [x, v] = make_vars("x", "v");

                    std::vector<double> init_state;
                    for (auto i = 0u; i < batch_size; ++i) {
                        init_state.push_back(0.05 + i / 100.);
                    }
                    for (auto i = 0u; i < batch_size; ++i) {
                        init_state.push_back(0.025 + i / 1000.);
                    }

                    auto ta = taylor_adaptive_batch<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                                            init_state,
                                                            batch_size,
                                                            kw::high_accuracy = ha,
                                                            kw::compact_mode = cm,
                                                            kw::opt_level = opt_level};

                    REQUIRE(ta.get_tc().size() == 2u * (ta.get_order() + 1u) * batch_size);

                    auto sa = xt::adapt(ta.get_state_data(), {2u, batch_size});
                    auto isa = xt::adapt(init_state.data(), {2u, batch_size});

                    {
                        ta.step(true);
                        auto &oc = ta.get_step_res();

                        for (auto i = 0u; i < batch_size; ++i) {
                            auto ret = xt::eval(xt::zeros<double>({2u}));

                            auto tca = xt::adapt(ta.get_tc(), {2u, ta.get_order() + 1u, batch_size});

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), 0);
                            REQUIRE(ret[0] == approximately(xt::view(isa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(isa, 1, i)[0], 10.));

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), std::get<1>(oc[i]));
                            REQUIRE(ret[0] == approximately(xt::view(sa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(sa, 1, i)[0], 10.));
                        }
                    }

                    init_state = ta.get_state();

                    {
                        ta.step_backward(true);
                        auto &oc = ta.get_step_res();

                        for (auto i = 0u; i < batch_size; ++i) {
                            auto ret = xt::eval(xt::zeros<double>({2u}));

                            auto tca = xt::adapt(ta.get_tc(), {2u, ta.get_order() + 1u, batch_size});

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), 0);
                            REQUIRE(ret[0] == approximately(xt::view(isa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(isa, 1, i)[0], 10.));

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), std::get<1>(oc[i]));
                            REQUIRE(ret[0] == approximately(xt::view(sa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(sa, 1, i)[0], 10.));
                        }
                    }

                    init_state = ta.get_state();

                    {
                        std::vector<double> max_delta_t;
                        for (auto i = 0u; i < batch_size; ++i) {
                            max_delta_t.push_back(1e-5 + i * 1e-5);
                        }

                        ta.step(max_delta_t, true);
                        auto &oc = ta.get_step_res();

                        for (auto i = 0u; i < batch_size; ++i) {
                            auto ret = xt::eval(xt::zeros<double>({2u}));

                            auto tca = xt::adapt(ta.get_tc(), {2u, ta.get_order() + 1u, batch_size});

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), 0);
                            REQUIRE(ret[0] == approximately(xt::view(isa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(isa, 1, i)[0], 10.));

                            horner_eval(ret, xt::view(std::as_const(tca), xt::all(), xt::all(), i),
                                        static_cast<int>(ta.get_order()), std::get<1>(oc[i]));
                            REQUIRE(ret[0] == approximately(xt::view(sa, 0, i)[0], 10.));
                            REQUIRE(ret[1] == approximately(xt::view(sa, 1, i)[0], 10.));
                        }
                    }
                }
            }
        }
    }
}

// A test to check that vector data passed to the constructor
// is moved into the integrator (and not just copied)
TEST_CASE("taylor scalar move")
{
    auto [x, v] = make_vars("x", "v");

    auto init_state = std::vector{-1., 0.};
    auto pars = std::vector{9.8};
    auto tes = std::vector{t_event<double>(v)};
    auto ntes = std::vector{nt_event<double>(v, [](taylor_adaptive<double> &, double, int) {})};

    auto s_data = init_state.data();
    auto p_data = pars.data();
    auto tes_data = tes.data();
    auto ntes_data = ntes.data();

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -par[0] * sin(x)},
                                      std::move(init_state),
                                      kw::pars = std::move(pars),
                                      kw::t_events = std::move(tes),
                                      kw::nt_events = std::move(ntes)};

    REQUIRE(s_data == ta.get_state().data());
    REQUIRE(p_data == ta.get_pars().data());
    REQUIRE(tes_data == ta.get_t_events().data());
    REQUIRE(ntes_data == ta.get_nt_events().data());
}

// A test to make sure the propagate functions deal correctly
// with trivial dynamics.
TEST_CASE("propagate trivial")
{
    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = 1_dbl}, {0, 0}};

    REQUIRE(std::get<0>(ta.propagate_for(1.2)) == taylor_outcome::time_limit);
    REQUIRE(std::get<0>(ta.propagate_until(2.3)) == taylor_outcome::time_limit);
    REQUIRE(std::get<0>(ta.propagate_grid({2.3, 3, 4, 5, 6, 7.})) == taylor_outcome::time_limit);
}

struct cb_functor_until {
    cb_functor_until() = default;
    cb_functor_until(cb_functor_until &&) noexcept = default;
    cb_functor_until(const cb_functor_until &)
    {
        ++n_copies;
    }
    bool operator()(taylor_adaptive<double> &) const
    {
        REQUIRE(n_copies == n_copies_after);

        return true;
    }
    inline static unsigned n_copies = 0;
    inline static unsigned n_copies_after = 0;
};

struct cb_functor_for {
    cb_functor_for() = default;
    cb_functor_for(cb_functor_for &&) noexcept = default;
    cb_functor_for(const cb_functor_for &)
    {
        ++n_copies;
    }
    bool operator()(taylor_adaptive<double> &) const
    {
        REQUIRE(n_copies == n_copies_after);

        return true;
    }
    inline static unsigned n_copies = 0;
    inline static unsigned n_copies_after = 0;
};

TEST_CASE("propagate for_until")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};
    auto ta_copy = ta;

    // Error modes.
    REQUIRE_THROWS_MATCHES(
        ta.propagate_until(std::numeric_limits<double>::infinity()), std::invalid_argument,
        Message("A non-finite time was passed to the propagate_until() function of an adaptive Taylor integrator"));

    REQUIRE_THROWS_MATCHES(
        ta.propagate_until(10., kw::max_delta_t = std::numeric_limits<double>::quiet_NaN()), std::invalid_argument,
        Message("A nan max_delta_t was passed to the propagate_until() function of an adaptive Taylor integrator"));

    REQUIRE_THROWS_MATCHES(ta.propagate_until(10., kw::max_delta_t = -1), std::invalid_argument,
                           Message("A non-positive max_delta_t was passed to the propagate_until() function of an "
                                   "adaptive Taylor integrator"));

    ta.set_time(std::numeric_limits<double>::infinity());

    REQUIRE_THROWS_MATCHES(ta.propagate_until(10.), std::invalid_argument,
                           Message("Cannot invoke the propagate_until() function of an adaptive Taylor integrator if "
                                   "the current time is not finite"));

    ta.set_time(std::numeric_limits<double>::lowest());

    REQUIRE_THROWS_MATCHES(ta.propagate_until(std::numeric_limits<double>::max()), std::invalid_argument,
                           Message("The final time passed to the propagate_until() function of an adaptive Taylor "
                                   "integrator results in an overflow condition"));

    ta.set_time(0.);

    // Propagate forward in time limiting the timestep size and passing in a callback.
    auto counter = 0ul;

    auto [oc, _1, _2, _3, _4, cb] = ta.propagate_until(
        10., kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        });
    auto oc_copy = std::get<0>(ta_copy.propagate_until(10.));
    REQUIRE(cb);

    REQUIRE(ta.get_time() == 10.);
    REQUIRE(counter == 100000ul);
    REQUIRE(oc == taylor_outcome::time_limit);

    REQUIRE(ta_copy.get_time() == 10.);
    REQUIRE(oc_copy == taylor_outcome::time_limit);

    REQUIRE(ta.get_state()[0] == approximately(ta_copy.get_state()[0], 1000.));
    REQUIRE(ta.get_state()[1] == approximately(ta_copy.get_state()[1], 1000.));

    // Do propagate_for() too.
    oc = std::get<0>(ta.propagate_for(
        10., kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        }));
    oc_copy = std::get<0>(ta_copy.propagate_for(10.));

    REQUIRE(ta.get_time() == 20.);
    REQUIRE(counter == 200000ul);
    REQUIRE(oc == taylor_outcome::time_limit);

    REQUIRE(ta_copy.get_time() == 20.);
    REQUIRE(oc_copy == taylor_outcome::time_limit);

    REQUIRE(ta.get_state()[0] == approximately(ta_copy.get_state()[0], 1000.));
    REQUIRE(ta.get_state()[1] == approximately(ta_copy.get_state()[1], 1000.));

    // Do backwards in time too.
    oc = std::get<0>(ta.propagate_for(
        -10., kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        }));
    oc_copy = std::get<0>(ta_copy.propagate_for(-10.));

    REQUIRE(ta.get_time() == 10.);
    REQUIRE(counter == 300000ul);
    REQUIRE(oc == taylor_outcome::time_limit);

    REQUIRE(ta_copy.get_time() == 10.);
    REQUIRE(oc_copy == taylor_outcome::time_limit);

    REQUIRE(ta.get_state()[0] == approximately(ta_copy.get_state()[0], 1000.));
    REQUIRE(ta.get_state()[1] == approximately(ta_copy.get_state()[1], 1000.));

    oc = std::get<0>(ta.propagate_until(
        0., kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        }));
    oc_copy = std::get<0>(ta_copy.propagate_until(0.));

    REQUIRE(ta.get_time() == 0.);
    REQUIRE(counter == 400000ul);
    REQUIRE(oc == taylor_outcome::time_limit);

    REQUIRE(ta_copy.get_time() == 0.);
    REQUIRE(oc_copy == taylor_outcome::time_limit);

    REQUIRE(ta.get_state()[0] == approximately(ta_copy.get_state()[0], 1000.));
    REQUIRE(ta.get_state()[1] == approximately(ta_copy.get_state()[1], 1000.));

    // Test the callback is moved.
    step_callback<double> f_cb_until(cb_functor_until{});
    value_ptr<cb_functor_until>(f_cb_until)->n_copies_after = value_ptr<cb_functor_until>(f_cb_until)->n_copies;
    auto out_cb = std::get<5>(ta.propagate_until(10., kw::callback = std::move(f_cb_until)));
    // Invoke again the callback to ensure no copies have been made.
    out_cb(ta);

    step_callback<double> f_cb_for(cb_functor_for{});
    value_ptr<cb_functor_for>(f_cb_for)->n_copies_after = value_ptr<cb_functor_for>(f_cb_for)->n_copies;
    out_cb = std::get<5>(ta.propagate_for(10., kw::callback = std::move(f_cb_for)));
    // Invoke again the callback to ensure no copies have been made.
    out_cb(ta);
    REQUIRE(value_isa<cb_functor_for>(out_cb));

    // Do the same test with the range overload, moving in the callbacks initially stored
    // in a range. This will check that the logic that converts the input range into
    // a step callback does proper forwarding.
    {
        std::vector cf_vec = {cb_functor_for{}, cb_functor_for{}};
        cf_vec[0].n_copies_after = cf_vec[0].n_copies;
        cf_vec[1].n_copies_after = cf_vec[1].n_copies;
        out_cb = std::get<5>(ta.propagate_for(
            10., kw::callback = cf_vec | std::views::transform([](cb_functor_for &c) -> cb_functor_for && {
                                    return std::move(c);
                                })));
        out_cb(ta);
        REQUIRE(value_isa<step_callback_set<double>>(out_cb));
    }

    {
        std::vector cf_vec = {cb_functor_until{}, cb_functor_until{}};
        cf_vec[0].n_copies_after = cf_vec[0].n_copies;
        cf_vec[1].n_copies_after = cf_vec[1].n_copies;
        out_cb = std::get<5>(ta.propagate_until(
            40., kw::callback = cf_vec | std::views::transform([](cb_functor_until &c) -> cb_functor_until && {
                                    return std::move(c);
                                })));
        out_cb(ta);
        REQUIRE(value_isa<step_callback_set<double>>(out_cb));
    }

    // Test interruption via callback.
    oc = std::get<0>(ta.propagate_for(100., kw::callback = [n = 0](auto &) mutable { return n++ == 2; }));
    REQUIRE(oc == taylor_outcome::cb_stop);
}

TEST_CASE("propagate for_until write_tc")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

    ta.propagate_until(
        10, kw::callback = [](auto &t) {
            REQUIRE(std::all_of(t.get_tc().begin(), t.get_tc().end(), [](const auto &val) { return val == 0.; }));
            return true;
        });

    ta.propagate_until(
        20, kw::write_tc = true, kw::callback = [](auto &t) {
            REQUIRE(!std::all_of(t.get_tc().begin(), t.get_tc().end(), [](const auto &val) { return val == 0.; }));
            return true;
        });

    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

    ta.propagate_for(
        10, kw::callback = [](auto &t) {
            REQUIRE(std::all_of(t.get_tc().begin(), t.get_tc().end(), [](const auto &val) { return val == 0.; }));
            return true;
        });

    ta.propagate_for(
        20, kw::write_tc = true, kw::callback = [](auto &t) {
            REQUIRE(!std::all_of(t.get_tc().begin(), t.get_tc().end(), [](const auto &val) { return val == 0.; }));
            return true;
        });
}

struct cb_functor_grid {
    cb_functor_grid() = default;
    cb_functor_grid(cb_functor_grid &&) noexcept = default;
    cb_functor_grid(const cb_functor_grid &)
    {
        ++n_copies;
    }
    bool operator()(taylor_adaptive<double> &) const
    {
        REQUIRE(n_copies == n_copies_after);

        return true;
    }
    inline static unsigned n_copies = 0;
    inline static unsigned n_copies_after = 0;
};

TEST_CASE("propagate grid")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};
    auto ta_copy = ta;

    // Error modes.
    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({1.}, kw::max_delta_t = std::numeric_limits<double>::quiet_NaN()), std::invalid_argument,
        Message("A nan max_delta_t was passed to the propagate_grid() function of an adaptive Taylor integrator"));
    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({1.}, kw::max_delta_t = -1.), std::invalid_argument,
        Message(
            "A non-positive max_delta_t was passed to the propagate_grid() function of an adaptive Taylor integrator"));

    ta.set_time(std::numeric_limits<double>::lowest());

    REQUIRE_THROWS_MATCHES(
        ta.propagate_grid({std::numeric_limits<double>::lowest(), std::numeric_limits<double>::max()}),
        std::invalid_argument,
        Message("The final time passed to the propagate_grid() function of an adaptive Taylor "
                "integrator results in an overflow condition"));

    ta.set_time(0.);

    // Propagate forward in time limiting the timestep size and passing in a callback.
    auto counter = 0ul;

    auto [oc, _1, _2, _3, cb, out] = ta.propagate_grid(
        {0., 1., 5., 10.}, kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        });

    REQUIRE(ta.get_time() == 10.);
    REQUIRE(counter == 100000ul);
    REQUIRE(cb);
    REQUIRE(oc == taylor_outcome::time_limit);

    // Backwards.
    std::tie(oc, _1, _2, _3, cb, out) = ta.propagate_grid(
        {10., 5., 1.}, kw::max_delta_t = 1e-4, kw::callback = [&counter](taylor_adaptive<double> &) {
            ++counter;
            return true;
        });

    REQUIRE(ta.get_time() == 1);
    REQUIRE(counter == 190000ul);
    REQUIRE(cb);
    REQUIRE(oc == taylor_outcome::time_limit);

    // Test the callback is moved.
    step_callback<double> f_cb_grid(cb_functor_grid{});
    value_ptr<cb_functor_grid>(f_cb_grid)->n_copies_after = value_ptr<cb_functor_grid>(f_cb_grid)->n_copies;
    auto out_cb = std::get<4>(ta.propagate_grid({1., 5., 10.}, kw::callback = std::move(f_cb_grid)));
    // Invoke again the callback to ensure no copies have been made.
    out_cb(ta);
    REQUIRE(value_isa<cb_functor_grid>(out_cb));

    // Do the same test with the range overload, moving in the callbacks initially stored
    // in a range. This will check that the logic that converts the input range into
    // a step callback does proper forwarding.
    std::vector cf_vec = {cb_functor_grid{}, cb_functor_grid{}};
    cf_vec[0].n_copies_after = cf_vec[0].n_copies;
    cf_vec[1].n_copies_after = cf_vec[1].n_copies;
    out_cb = std::get<4>(ta.propagate_grid(
        {10., 11., 12.}, kw::callback = cf_vec | std::views::transform([](cb_functor_grid &c) -> cb_functor_grid && {
                                            return std::move(c);
                                        })));
    out_cb(ta);
    REQUIRE(value_isa<step_callback_set<double>>(out_cb));
    REQUIRE(value_isa<cb_functor_grid>(value_ref<step_callback_set<double>>(out_cb)[0]));

    // Test interruption via callback.
    oc = std::get<0>(ta.propagate_grid({12., 13., 24.}, kw::callback = [n = 0](auto &) mutable { return n++ == 2; }));
    REQUIRE(oc == taylor_outcome::cb_stop);
}

// Test the stream operator of the outcome enum.
TEST_CASE("outcome stream")
{
    {
        std::ostringstream oss;

        oss << taylor_outcome::success;

        REQUIRE(oss.str() == "taylor_outcome::success");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome::step_limit;

        REQUIRE(oss.str() == "taylor_outcome::step_limit");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome::time_limit;

        REQUIRE(oss.str() == "taylor_outcome::time_limit");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome::err_nf_state;

        REQUIRE(oss.str() == "taylor_outcome::err_nf_state");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome::cb_stop;

        REQUIRE(oss.str() == "taylor_outcome::cb_stop");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome{0};

        REQUIRE(oss.str() == "taylor_outcome::terminal_event_0 (continuing)");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome{42};

        REQUIRE(oss.str() == "taylor_outcome::terminal_event_42 (continuing)");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome{-1};

        REQUIRE(oss.str() == "taylor_outcome::terminal_event_0 (stopping)");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome{-43};

        REQUIRE(oss.str() == "taylor_outcome::terminal_event_42 (stopping)");
    }

    {
        std::ostringstream oss;

        oss << taylor_outcome{static_cast<std::int64_t>(taylor_outcome::cb_stop) - 1};

        REQUIRE(oss.str() == "taylor_outcome::??");
    }
}

// Test the stream operator of the event direction enum.
TEST_CASE("event direction stream")
{
    {
        std::ostringstream oss;

        oss << event_direction{-1};

        REQUIRE(oss.str() == "event_direction::negative");
    }

    {
        std::ostringstream oss;

        oss << event_direction{0};

        REQUIRE(oss.str() == "event_direction::any");
    }

    {
        std::ostringstream oss;

        oss << event_direction{1};

        REQUIRE(oss.str() == "event_direction::positive");
    }

    {
        std::ostringstream oss;

        oss << event_direction{-2};

        REQUIRE(oss.str() == "event_direction::??");
    }

    {
        std::ostringstream oss;

        oss << event_direction{2};

        REQUIRE(oss.str() == "event_direction::??");
    }
}

// Test the interruption of the propagate_*() functions via callback.
TEST_CASE("cb interrupt")
{
    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}};

    // propagate_for/until().
    {
        auto res = ta.propagate_until(1., kw::callback = [](auto &) { return false; });

        REQUIRE(std::get<0>(res) == taylor_outcome::cb_stop);
        REQUIRE(std::get<3>(res) == 1u);
        REQUIRE(ta.get_time() < 1.);

        auto counter = 0u;
        res = ta.propagate_for(10., kw::callback = [&counter](auto &) { return counter++ != 5u; });

        REQUIRE(std::get<0>(res) == taylor_outcome::cb_stop);
        REQUIRE(std::get<3>(res) == 6u);
        REQUIRE(ta.get_time() < 11.);
    }

    // propagate_grid().
    {
        ta.set_time(10.);
        auto res = ta.propagate_grid({10., 11., 12.}, kw::callback = [](auto &) { return false; });

        REQUIRE(std::get<0>(res) == taylor_outcome::cb_stop);
        REQUIRE(std::get<3>(res) == 1u);
        REQUIRE(std::get<4>(res));
        REQUIRE(std::get<5>(res).size() == 2u);
        REQUIRE(ta.get_time() < 11.);

        auto counter = 0u;
        ta.set_dtime(11., 1e-16);
        res = ta.propagate_grid(
            {11., 12., 13., 14, 15, 16, 17, 18, 19}, kw::callback = [&counter](auto &) { return counter++ != 5u; });

        REQUIRE(std::get<0>(res) == taylor_outcome::cb_stop);
        REQUIRE(std::get<3>(res) == 6u);
        REQUIRE(std::get<4>(res));
        REQUIRE(std::get<5>(res).size() < 9u);
        REQUIRE(ta.get_time() < 19.);

        // Check that stopping via cb still processes the grid points
        // within the last taken step.
        ta.propagate_until(11.);
        res = ta.propagate_grid(
            {11., 11. + 1e-6, 11. + 2e-6, 12., 13., 14, 15, 16, 17, 18, 19},
            kw::callback = [](auto &) { return false; });

        REQUIRE(std::get<0>(res) == taylor_outcome::cb_stop);
        REQUIRE(std::get<4>(res));
        REQUIRE(std::get<5>(res).size() == 6u);
        REQUIRE(ta.get_time() < 19.);
    }
}

// Test wrong number of params provided upon construction
// of the integrator.
TEST_CASE("param wrong number")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    REQUIRE_THROWS_MATCHES(
        (void)(taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                       {0.05, 0.025},
                                       kw::pars = std::vector{1., 2.},
                                       kw::t_events = {t_event<double>(v - par[0])}}),
        std::invalid_argument,
        Message("Invalid number of parameter values passed to the constructor of an adaptive "
                "Taylor integrator: 2 parameter value(s) were passed, but the ODE system contains 1 parameter(s)"));

    REQUIRE_THROWS_MATCHES(
        (void)(taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                       {0.05, 0.025},
                                       kw::pars = std::vector{1.},
                                       kw::t_events = {t_event<double>(v - par[1])}}),
        std::invalid_argument,
        Message("Invalid number of parameter values passed to the constructor of an adaptive "
                "Taylor integrator: 1 parameter value(s) were passed, but the ODE system contains 2 parameter(s)"));
}

// Test to check that the parameter values are zeroed out
// when an empty pars array is passed on construction.
TEST_CASE("param auto setup")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>{
        {prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}, kw::t_events = {t_event<double>(v - par[3])}};
    REQUIRE(ta.get_pars() == std::vector{0., 0., 0., 0.});

    ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                 {0.05, 0.025},
                                 kw::pars = std::vector<double>{},
                                 kw::t_events = {t_event<double>(v - par[3])}};
    REQUIRE(ta.get_pars() == std::vector{0., 0., 0., 0.});
}

// Test case for bug: parameters in event equations are ignored
// in the determination of the total number of params in a system.
TEST_CASE("param deduction from events")
{
    auto [x, v] = make_vars("x", "v");

    // Terminal events.
    {
        auto ta = taylor_adaptive<double>{
            {prime(x) = v, prime(v) = -9.8 * sin(x)}, {0.05, 0.025}, kw::t_events = {t_event<double>(v - par[0])}};

        REQUIRE(ta.get_pars().size() == 1u);
    }

    // Non-terminal events.
    {
        auto ta = taylor_adaptive<double>{
            {prime(x) = v, prime(v) = -9.8 * sin(x)},
            {0.05, 0.025},
            kw::nt_events = {nt_event<double>(v - par[1], [](taylor_adaptive<double> &, double, int) {})}};

        REQUIRE(ta.get_pars().size() == 2u);
    }

    // Both.
    {
        auto ta = taylor_adaptive<double>{
            {prime(x) = v, prime(v) = -9.8 * sin(x)},
            {0.05, 0.025},
            kw::t_events = {t_event<double>(v - par[10])},
            kw::nt_events = {nt_event<double>(v - par[1], [](taylor_adaptive<double> &, double, int) {})}};

        REQUIRE(ta.get_pars().size() == 11u);
    }
}

struct s11n_nt_cb {
    void operator()(taylor_adaptive<double> &, double, int) const {}

private:
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive &, unsigned)
    {
    }
};

HEYOKA_S11N_CALLABLE_EXPORT(s11n_nt_cb, false, void, taylor_adaptive<double> &, double, int);

struct s11n_t_cb {
    bool operator()(taylor_adaptive<double> &, int) const
    {
        return false;
    }

private:
    friend class boost::serialization::access;
    template <typename Archive>
    void serialize(Archive &, unsigned)
    {
    }
};

HEYOKA_S11N_CALLABLE_EXPORT(s11n_t_cb, false, bool, taylor_adaptive<double> &, int);

template <typename Oa, typename Ia>
void s11n_test_impl()
{
    auto [x, v] = make_vars("x", "v");

    // A test with events.
    {
        auto ta = taylor_adaptive<double>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                          {0., 0.5},
                                          kw::t_events = {t_event<double>(v, kw::callback = s11n_t_cb{})},
                                          kw::nt_events = {nt_event<double>(v - par[0], s11n_nt_cb{})},
                                          kw::pars = std::vector<double>{-1e-4},
                                          kw::high_accuracy = true,
                                          kw::compact_mode = true,
                                          kw::parjit = detail::default_parjit};

        REQUIRE(ta.get_tol() == std::numeric_limits<double>::epsilon());
        REQUIRE(ta.get_high_accuracy());
        REQUIRE(ta.get_compact_mode());

        auto oc = std::get<0>(ta.step(true));
        while (oc == taylor_outcome::success) {
            oc = std::get<0>(ta.step(true));
        }

        std::stringstream ss;

        {
            Oa oa(ss);

            oa << ta;
        }

        auto ta_copy = ta;
        ta = taylor_adaptive<double>{
            {prime(x) = x}, {0.123}, kw::tol = 1e-3, kw::t_events = {t_event<double>(x, kw::callback = s11n_t_cb{})}};
        REQUIRE(!ta.get_high_accuracy());
        REQUIRE(!ta.get_compact_mode());

        {
            Ia ia(ss);

            ia >> ta;
        }

        REQUIRE(std::get<1>(ta.get_llvm_state()).get_ir() == std::get<1>(ta_copy.get_llvm_state()).get_ir());
        REQUIRE(ta.get_decomposition() == ta_copy.get_decomposition());
        REQUIRE(ta.get_order() == ta_copy.get_order());
        REQUIRE(ta.get_tol() == ta_copy.get_tol());
        REQUIRE(ta.get_high_accuracy() == ta_copy.get_high_accuracy());
        REQUIRE(ta.get_compact_mode() == ta_copy.get_compact_mode());
        REQUIRE(ta.get_dim() == ta_copy.get_dim());
        REQUIRE(ta.get_time() == ta_copy.get_time());
        REQUIRE(ta.get_state() == ta_copy.get_state());
        REQUIRE(ta.get_pars() == ta_copy.get_pars());
        REQUIRE(ta.get_tc() == ta_copy.get_tc());
        REQUIRE(ta.get_last_h() == ta_copy.get_last_h());
        REQUIRE(ta.get_d_output() == ta_copy.get_d_output());
        REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_ir() == std::get<1>(ta.get_llvm_state()).get_ir());
        REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_bc() == std::get<1>(ta.get_llvm_state()).get_bc());
        REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_parjit() == std::get<1>(ta.get_llvm_state()).get_parjit());

        REQUIRE(value_type_index(ta.get_t_events()[0].get_callback())
                == value_type_index(ta_copy.get_t_events()[0].get_callback()));
        REQUIRE(ta.get_t_events()[0].get_cooldown() == ta_copy.get_t_events()[0].get_cooldown());
        REQUIRE(ta.get_te_cooldowns()[0] == ta_copy.get_te_cooldowns()[0]);

        REQUIRE(value_type_index(ta.get_nt_events()[0].get_callback())
                == value_type_index(ta_copy.get_nt_events()[0].get_callback()));

        REQUIRE(ta.get_sys() == ta_copy.get_sys());

        // Take a step in ta and in ta_copy.
        ta.step(true);
        ta_copy.step(true);

        REQUIRE(ta.get_time() == ta_copy.get_time());
        REQUIRE(ta.get_state() == ta_copy.get_state());
        REQUIRE(ta.get_tc() == ta_copy.get_tc());
        REQUIRE(ta.get_last_h() == ta_copy.get_last_h());

        ta.update_d_output(-.1, true);
        ta_copy.update_d_output(-.1, true);

        REQUIRE(ta.get_d_output() == ta_copy.get_d_output());

        // Also run a propagation with continuous output to test that
        // the m_tplt_state member is correctly copied.
        auto prop_res = ta.propagate_for(10., kw::c_output = true);
        auto prop_copy_res = ta_copy.propagate_for(10., kw::c_output = true);
        REQUIRE((*std::get<4>(prop_res))(4.1) == (*std::get<4>(prop_copy_res))(4.1));
    }

    // Test without events.
    {
        auto ta = taylor_adaptive<double>{
            {prime(x) = v, prime(v) = -9.8 * sin(x + par[0])}, {0., 0.5}, kw::pars = std::vector<double>{-1e-4}};

        for (auto i = 0; i < 10; ++i) {
            ta.step();
        }

        std::stringstream ss;

        {
            Oa oa(ss);

            oa << ta;
        }

        auto ta_copy = ta;
        ta = taylor_adaptive<double>{{prime(x) = x}, {0.123}, kw::tol = 1e-3};

        {
            Ia ia(ss);

            ia >> ta;
        }

        REQUIRE(std::get<0>(ta.get_llvm_state()).get_ir() == std::get<0>(ta_copy.get_llvm_state()).get_ir());
        REQUIRE(ta.get_decomposition() == ta_copy.get_decomposition());
        REQUIRE(ta.get_order() == ta_copy.get_order());
        REQUIRE(ta.get_dim() == ta_copy.get_dim());
        REQUIRE(ta.get_time() == ta_copy.get_time());
        REQUIRE(ta.get_state() == ta_copy.get_state());
        REQUIRE(ta.get_pars() == ta_copy.get_pars());
        REQUIRE(ta.get_tc() == ta_copy.get_tc());
        REQUIRE(ta.get_last_h() == ta_copy.get_last_h());
        REQUIRE(ta.get_d_output() == ta_copy.get_d_output());
        REQUIRE(std::get<0>(ta_copy.get_llvm_state()).get_ir() == std::get<0>(ta.get_llvm_state()).get_ir());
        REQUIRE(std::get<0>(ta_copy.get_llvm_state()).get_bc() == std::get<0>(ta.get_llvm_state()).get_bc());

        // Take a step in ta and in ta_copy.
        ta.step(true);
        ta_copy.step(true);

        REQUIRE(ta.get_time() == ta_copy.get_time());
        REQUIRE(ta.get_state() == ta_copy.get_state());
        REQUIRE(ta.get_tc() == ta_copy.get_tc());
        REQUIRE(ta.get_last_h() == ta_copy.get_last_h());

        ta.update_d_output(-.1, true);
        ta_copy.update_d_output(-.1, true);

        REQUIRE(ta.get_d_output() == ta_copy.get_d_output());
    }
}

TEST_CASE("s11n")
{
    s11n_test_impl<boost::archive::binary_oarchive, boost::archive::binary_iarchive>();
}

TEST_CASE("def ctor")
{
    auto tester = [](auto fp_x) {
        using fp_t = decltype(fp_x);

        // NOTE: nothing to test here, def ctor in invalid state.
        taylor_adaptive<fp_t> ta;
    };

    tuple_for_each(fixed_fp_types, tester);
}

TEST_CASE("copy semantics")
{
    using fp_t = double;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<fp_t>{{prime(x) = v, prime(v) = -9.8 * sin(x)},
                                    {0., 0.5},
                                    kw::t_events = {t_event<fp_t>(v, kw::callback = s11n_t_cb{})},
                                    kw::nt_events = {nt_event<fp_t>(v - par[0], s11n_nt_cb{})},
                                    kw::pars = std::vector<fp_t>{-1e-4},
                                    kw::high_accuracy = true,
                                    kw::compact_mode = true,
                                    kw::tol = 1e-11,
                                    kw::parjit = detail::default_parjit};

    auto ta_copy = ta;

    REQUIRE(ta_copy.get_nt_events().size() == 1u);
    REQUIRE(ta_copy.get_t_events().size() == 1u);
    REQUIRE(ta_copy.get_tol() == ta.get_tol());
    REQUIRE(ta_copy.get_high_accuracy() == ta.get_high_accuracy());
    REQUIRE(ta_copy.get_compact_mode() == ta.get_compact_mode());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_ir() == std::get<1>(ta.get_llvm_state()).get_ir());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_bc() == std::get<1>(ta.get_llvm_state()).get_bc());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_parjit() == std::get<1>(ta.get_llvm_state()).get_parjit());

    ta.step();
    ta_copy.step();

    REQUIRE(ta.get_state() == ta_copy.get_state());
    REQUIRE(ta.get_dtime() == ta_copy.get_dtime());

    // Also run a propagation with continuous output to test that
    // the m_tplt_state member is correctly copied.
    auto prop_res = ta.propagate_for(10., kw::c_output = true);
    auto prop_copy_res = ta_copy.propagate_for(10., kw::c_output = true);
    REQUIRE((*std::get<4>(prop_res))(4.1) == (*std::get<4>(prop_copy_res))(4.1));

    ta_copy = taylor_adaptive<fp_t>{};
    ta_copy = ta;

    REQUIRE(ta_copy.get_nt_events().size() == 1u);
    REQUIRE(ta_copy.get_t_events().size() == 1u);
    REQUIRE(ta_copy.get_tol() == ta.get_tol());
    REQUIRE(ta_copy.get_high_accuracy() == ta.get_high_accuracy());
    REQUIRE(ta_copy.get_compact_mode() == ta.get_compact_mode());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_ir() == std::get<1>(ta.get_llvm_state()).get_ir());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_bc() == std::get<1>(ta.get_llvm_state()).get_bc());
    REQUIRE(std::get<1>(ta_copy.get_llvm_state()).get_parjit() == std::get<1>(ta.get_llvm_state()).get_parjit());

    ta.step();
    ta_copy.step();

    REQUIRE(ta.get_state() == ta_copy.get_state());
    REQUIRE(ta.get_dtime() == ta_copy.get_dtime());

    prop_res = ta.propagate_for(10., kw::c_output = true);
    prop_copy_res = ta_copy.propagate_for(10., kw::c_output = true);
    REQUIRE((*std::get<4>(prop_res))(14.1) == (*std::get<4>(prop_copy_res))(14.1));
}

// Trigger a specific codepath in a compact mode simplification
// which is otherwise untriggered in the rest of the test suite.
TEST_CASE("cm simpl repeat fail")
{
    auto [x, y, z, t] = make_vars("x", "y", "z", "t");

    auto ta = taylor_adaptive<double>{{prime(x) = x + y, prime(y) = x + z, prime(z) = y + z, prime(t) = z + t},
                                      {0.1, 0.2, 0.3, 0.4},
                                      kw::compact_mode = true};
}

// Test error codepaths when there are no events defined.
TEST_CASE("no events error")
{
    using Catch::Matchers::Message;

    auto sys = model::nbody(2, kw::masses = {1., 0.});

    using t_ev_t = t_event<double>;

    {
        auto tad
            = taylor_adaptive<double>{sys, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0}, kw::t_events = {t_ev_t("x_0"_var)}};

        REQUIRE(tad.with_events());
    }

    {
        auto tad = taylor_adaptive<double>{sys, {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0}};

        REQUIRE(!tad.with_events());
        REQUIRE_THROWS_MATCHES(tad.get_t_events(), std::invalid_argument,
                               Message("No events were defined for this integrator"));
        REQUIRE_THROWS_MATCHES(tad.get_te_cooldowns(), std::invalid_argument,
                               Message("No events were defined for this integrator"));
        REQUIRE_THROWS_MATCHES(tad.get_nt_events(), std::invalid_argument,
                               Message("No events were defined for this integrator"));

        // The reset functions are no-ops.
        REQUIRE_NOTHROW(tad.reset_cooldowns());
        REQUIRE_NOTHROW(tad.reset_event_signs());
    }

    // The reset functions are noexcept.
    REQUIRE(noexcept(std::declval<taylor_adaptive<double> &>().reset_cooldowns()));
    REQUIRE(noexcept(std::declval<taylor_adaptive<double> &>().reset_event_signs()));
}

// The time setters reset the cooldowns, even if the time does not change. Throwing setters leave the cooldowns
// untouched.
TEST_CASE("time setters reset cooldowns")
{
    using ta_t = taylor_adaptive<double>;
    using t_ev_t = ta_t::t_event_t;

    // Helper to create an integrator in which the cooldown of the terminal event is engaged.
    const auto make_ta = [] {
        auto x = make_vars("x");

        // NOTE: the terminal event triggers at t = 0.5, and its callback lets the integration continue.
        auto ta = ta_t{{prime(x) = 1_dbl}, {-.5}, kw::t_events = {t_ev_t(x, kw::callback = [](ta_t &, int) {
                                                                      return true;
                                                                  })}};

        REQUIRE(std::get<0>(ta.step(1.)) == taylor_outcome{0});
        REQUIRE(ta.get_te_cooldowns()[0]);

        return ta;
    };

    // A throwing setter leaves the cooldown untouched.
    {
        auto ta = make_ta();

        REQUIRE_THROWS_AS(ta.set_dtime(1., 2.), std::invalid_argument);
        REQUIRE(ta.get_te_cooldowns()[0]);
    }

    // The setters reset the cooldown.
    const std::vector<std::function<void(ta_t &)>> setters
        = {[](ta_t &ta) { ta.set_time(ta.get_time()); },
           [](ta_t &ta) {
               const auto [hi, lo] = ta.get_dtime();
               ta.set_dtime(hi, lo);
           }};

    for (const auto &setter : setters) {
        auto ta = make_ta();

        setter(ta);
        REQUIRE(!ta.get_te_cooldowns()[0]);
    }
}

// Test case for the propagate_*() functions not considering
// the last step in the step count if the integration is stopped
// by a terminal event.
TEST_CASE("propagate step count te stop bug")
{
    using fp_t = double;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<fp_t>{
        {prime(x) = v, prime(v) = -9.8 * sin(x)}, {0., 0.5}, kw::t_events = {t_event<fp_t>(x - 1e-6)}};

    auto nsteps = std::get<3>(ta.propagate_until(10.));

    REQUIRE(nsteps == 1u);

    ta = taylor_adaptive<fp_t>{
        {prime(x) = v, prime(v) = -9.8 * sin(x)}, {0., 0.5}, kw::t_events = {t_event<fp_t>(x - 1e-6)}};

    nsteps = std::get<3>(ta.propagate_grid({0., 1., 2.}));

    REQUIRE(nsteps == 1u);
}

// Test case for an issue related to the aliasing of grid data
// in propagate_grid() with internal integrator state.
TEST_CASE("propagate grid alias bug")
{
    using fp_t = double;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<fp_t>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0., 0.5}};

    auto [_0, _1, _2, _3, _4, grid_out] = ta.propagate_grid(ta.get_state());

    ta.get_state_data()[0] = 0.;
    ta.get_state_data()[1] = 0.5;
    ta.set_time(0);

    REQUIRE(grid_out[0] == 0);
    REQUIRE(grid_out[1] == 0.5);

    ta.propagate_until(0.5);

    REQUIRE(grid_out[2] == approximately(ta.get_state()[0]));
    REQUIRE(grid_out[3] == approximately(ta.get_state()[1]));
}

TEST_CASE("get_set_dtime")
{
    using fp_t = double;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<fp_t>{{prime(x) = v, prime(v) = -9.8 * sin(x)}, {0., 0.5}};

    ta.step();

    REQUIRE(ta.get_dtime().first != 0);
    REQUIRE(ta.get_dtime().second == 0);

    for (auto i = 0; i < 1000; ++i) {
        ta.step();
    }

    REQUIRE(ta.get_dtime().first != 0);
    REQUIRE(ta.get_dtime().second != 0);

    auto dtm = ta.get_dtime();
    ta.set_dtime(dtm.first, dtm.second);
    REQUIRE(ta.get_dtime() == dtm);

    ta.set_dtime(4., 3.);
    REQUIRE(ta.get_dtime().first == 7);
    REQUIRE(ta.get_dtime().second == 0);

    ta.set_dtime(3., std::numeric_limits<double>::epsilon());
    REQUIRE(ta.get_dtime().first == 3);
    REQUIRE(ta.get_dtime().second == std::numeric_limits<double>::epsilon());

    // Error logic.
    REQUIRE_THROWS_AS(ta.set_dtime(std::numeric_limits<double>::infinity(), 1.), std::invalid_argument);
    REQUIRE_THROWS_AS(ta.set_dtime(1., std::numeric_limits<double>::infinity()), std::invalid_argument);
    REQUIRE_THROWS_AS(ta.set_dtime(3., 4.), std::invalid_argument);
}

// Check the callback is invoked when the integration is stopped
// by a terminal event.
TEST_CASE("callback ste")
{
    auto tester = [](auto fp_x) {
        using fp_t = decltype(fp_x);

        auto [x, v] = make_vars("x", "v");

        using ev_t = typename taylor_adaptive<fp_t>::t_event_t;
        auto ta = taylor_adaptive<fp_t>{
            {prime(x) = v, prime(v) = -9.8 * sin(x)}, {fp_t(-0.0001), fp_t(0.025)}, kw::t_events = {ev_t(x)}};

        int n_invoked = 0;
        auto pcb = [&n_invoked](auto &) {
            ++n_invoked;

            return true;
        };

        const auto [oc, min_h, max_h, nsteps, _1, _2] = ta.propagate_until(10, kw::callback = pcb);

        REQUIRE(oc == taylor_outcome{-1});
        REQUIRE(nsteps == 1u);
        REQUIRE(n_invoked == 1);
    };

    tuple_for_each(fixed_fp_types, tester);
}

// Test for an issue arising when propagate_grid()
// would not write the TCs necessary to the computation
// of the dense output for some grid points.
TEST_CASE("propagate_grid tc issue")
{
    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive<double>({prime(x) = v, prime(v) = -x}, {0., 1});

    ta.propagate_until(-.5);
    ta.set_dtime(-.5, -1e-20);
    std::vector t_grid = {-.5, -.4999, .1, .2};

    auto [oc, _1, _2, _3, _4, out] = ta.propagate_grid(t_grid);

    REQUIRE(oc == taylor_outcome::time_limit);

    for (auto i = 0u; i < 4u; ++i) {
        REQUIRE(out[i * 2u] == approximately(std::sin(t_grid[i])));
        REQUIRE(out[i * 2u + 1u] == approximately(std::cos(t_grid[i])));
    }
}

// Test that when propagate_grid() runs into a stopping terminal
// event all the grid points within the last taken step are
// processed.
TEST_CASE("propagate_grid ste")
{
    auto [x, v] = make_vars("x", "v");

    using ev_t = typename taylor_adaptive<double>::t_event_t;

    auto ta = taylor_adaptive<double>({prime(x) = v, prime(v) = -x}, {0., 1}, kw::t_events = {ev_t(heyoka::time - .1)});

    std::vector t_grid = {0., .1 - 2e-6, .1 - 1e-6, .1 + 1e-6};

    auto [oc, _1, _2, _3, _4, out] = ta.propagate_grid(t_grid);

    REQUIRE(oc == taylor_outcome{-1});

    REQUIRE(out.size() == 6u);

    for (auto i = 0u; i < 3u; ++i) {
        REQUIRE(out[i * 2u] == approximately(std::sin(t_grid[i])));
        REQUIRE(out[i * 2u + 1u] == approximately(std::cos(t_grid[i])));
    }
}

TEST_CASE("ctad")
{
    auto [x, v] = make_vars("x", "v");

    // With vector first.
    {
        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector{0., 1.});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<double>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, std::vector{0., 1.});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }

#if defined(HEYOKA_HAVE_LONG_DOUBLE)
    {
        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector{0.l, 1.l});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<long double>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, std::vector{0.l, 1.l});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }
#endif

#if defined(HEYOKA_HAVE_REAL128)
    {
        using namespace mppp::literals;

        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector{0._rq, 1._rq});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<mppp::real128>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, std::vector{0._rq, 1._rq});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }
#endif

    // With init list.
    {
        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, {0., 1.});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<double>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, {0., 1.});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }

#if defined(HEYOKA_HAVE_LONG_DOUBLE)
    {
        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, {0.l, 1.l});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<long double>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, {0.l, 1.l});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }
#endif

#if defined(HEYOKA_HAVE_REAL128)
    {
        using namespace mppp::literals;

        auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, {0._rq, 1._rq});

        REQUIRE(std::is_same_v<decltype(ta), taylor_adaptive<mppp::real128>>);
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);

        ta = taylor_adaptive({{v, v}, {x, -x}}, {0._rq, 1._rq});
        REQUIRE(ta.get_state()[0] == 0);
        REQUIRE(ta.get_state()[1] == 1);
    }
#endif
}

// Test to check that event callbacks which try to change the time coordinate
// result in an exception being thrown.
TEST_CASE("event cb time")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    using nt_ev_t = taylor_adaptive<double>::nt_event_t;
    using t_ev_t = taylor_adaptive<double>::t_event_t;

    // With non-terminal event first.
    auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                              kw::nt_events = {nt_ev_t(x - 1e-5, [](auto &tint, auto, auto) { tint.set_time(-10.); })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::nt_events = {nt_ev_t(x - 1e-5, [](auto &tint, auto, auto) { tint.set_dtime(-10., 0.); })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_dtime()' while the integrator is stepping/propagating"));

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::nt_events = {nt_ev_t(x - 1e-5, [](auto &tint, auto, auto) {
                             tint.set_time(std::numeric_limits<double>::infinity());
                         })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::nt_events = {nt_ev_t(x - 1e-5, [](auto &tint, auto, auto) {
                             tint.set_time(std::numeric_limits<double>::quiet_NaN());
                         })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));

    // Check that the exception is raised as soon as a callback tries to change the time coordinate, so that the
    // callbacks of later events are not executed, and that the time coordinate is not changed.
    //
    // NOTE: the two events trigger at different times, so that the order of invocation of the callbacks is known.
    bool trigger0 = false, trigger1 = false;

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::nt_events = {nt_ev_t(x - 1e-5,
                                                  [&](auto &tint, auto, auto) {
                                                      trigger0 = true;
                                                      tint.set_time(std::numeric_limits<double>::quiet_NaN());
                                                  }),
                                          nt_ev_t(x - 2e-5, [&](auto &, auto, auto) { trigger1 = true; })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));
    REQUIRE(trigger0);
    REQUIRE(!trigger1);
    REQUIRE(std::isfinite(ta.get_time()));

    // With terminal event: the callbacks of the non-terminal events are executed before the callback of the terminal
    // event, which then tries to change the time coordinate.
    trigger0 = false;
    trigger1 = false;
    bool trigger2 = false;

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::nt_events = {nt_ev_t(x - 1e-5, [&](auto &, auto, auto) { trigger0 = true; }),
                                          nt_ev_t(x - 1e-5, [&](auto &, auto, auto) { trigger1 = true; })},
                         kw::t_events = {t_ev_t(
                             x - 2e-5, kw::callback = [&](auto &tint, auto) {
                                 trigger2 = true;

                                 tint.set_time(-10.);

                                 return true;
                             })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));

    REQUIRE(trigger0);
    REQUIRE(trigger1);
    REQUIRE(trigger2);
    REQUIRE(ta.get_time() > 0);

    ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector<double>{0., 1.},
                         kw::t_events = {t_ev_t(
                             x - 1e-5, kw::callback = [](auto &tint, auto) {
                                 tint.set_time(std::numeric_limits<double>::infinity());

                                 return true;
                             })});

    REQUIRE_THROWS_MATCHES(
        ta.step(), std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));
}

// Test that non-finite values in the Taylor coefficients of the event equations result in err_nf_state, without any
// event callback being invoked.
TEST_CASE("event nf inputs")
{
    auto [x, v] = make_vars("x", "v");

    using nt_ev_t = taylor_adaptive<double>::nt_event_t;
    using t_ev_t = taylor_adaptive<double>::t_event_t;

    // Number of invocations of the event callbacks.
    unsigned n_cb = 0;

    // Factories of integrators with a non-terminal or a terminal event v + par[0], where par[0] is set to p.
    //
    // NOTE: the Taylor coefficients of order > 0 of the events are those of v, thus only the order-0 coefficient is
    // affected by the value of p.
    const auto make_nt_ta = [&](double p) {
        return taylor_adaptive<double>({prime(x) = v, prime(v) = -sin(x)}, {0.05, 0.025}, kw::pars = {p},
                                       kw::nt_events = {nt_ev_t(v + par[0], [&n_cb](auto &, auto, auto) { ++n_cb; })});
    };
    const auto make_t_ta = [&](double p) {
        return taylor_adaptive<double>({prime(x) = v, prime(v) = -sin(x)}, {0.05, 0.025}, kw::pars = {p},
                                       kw::t_events = {t_ev_t(
                                           v + par[0], kw::callback = [&n_cb](auto &, auto) {
                                               ++n_cb;
                                               return true;
                                           })});
    };

    // Run the checks on the integrators created by make_ta with par[0] set to p.
    const auto check = [&n_cb](const auto &make_ta, double p) {
        n_cb = 0;

        // Single step.
        auto ta = make_ta(p);
        const auto [oc, h] = ta.step(10.);
        REQUIRE(oc == taylor_outcome::err_nf_state);
        REQUIRE(n_cb == 0u);

        if (std::isnan(p)) {
            // A NaN in the Taylor coefficients of the events propagates to the timestep.
            REQUIRE(std::isnan(h));
        } else {
            // An infinite order-0 Taylor coefficient of the events makes the deduced timestep equal to max_delta_t.
            // The time and the last timestep are updated nevertheless.
            REQUIRE(h == 10.);
            REQUIRE(ta.get_time() == 10.);
            REQUIRE(ta.get_last_h() == 10.);
        }

        // propagate_until().
        ta = make_ta(p);
        REQUIRE(std::get<0>(ta.propagate_until(10.)) == taylor_outcome::err_nf_state);
        REQUIRE(n_cb == 0u);
    };

    for (const auto p : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        check(make_nt_ta, p);
        check(make_t_ta, p);
    }
}

// Step callback whose pre_hook() invokes step() on the integrator.
struct pre_hook_step_cb {
    bool operator()(taylor_adaptive<double> &) const
    {
        return true;
    }
    void pre_hook(taylor_adaptive<double> &ta) const
    {
        ta.step();
    }
};

// Test that invoking the step()/propagate_*() functions on an integrator from within one of its own callbacks throws,
// that the integrator is usable after the exception, and that copy-assigning or deserialising into an integrator from
// within one of its own callbacks throws.
TEST_CASE("busy flag")
{
    using Catch::Matchers::Message;

    using ta_t = taylor_adaptive<double>;

    auto [x, v] = make_vars("x", "v");

    // The error message produced by the invocation of the function fname() on a busy integrator.
    const auto busy_msg = [](const std::string &fname) {
        return Message("Cannot invoke the function '" + fname + "()' while the integrator is stepping/propagating");
    };

    // Invocations of the step()/propagate_*() functions, together with the names of the functions.
    const std::vector<std::pair<std::string, std::function<void(ta_t &)>>> nested_calls
        = {{"step", [](ta_t &t) { t.step(); }},
           {"step", [](ta_t &t) { t.step(1.); }},
           {"step_backward", [](ta_t &t) { t.step_backward(); }},
           {"propagate_until", [](ta_t &t) { t.propagate_until(1.); }},
           {"propagate_for", [](ta_t &t) { t.propagate_for(1.); }},
           {"propagate_grid", [](ta_t &t) { t.propagate_grid({0., 1.}); }}};

    // Event callbacks.
    {
        // The action performed by the event callback. It is performed at most once, and then it is reset.
        std::function<void(ta_t &)> ev_action;

        // NOTE: v starts from a small positive value and decreases, thus the event v = 0 triggers early in the first
        // step.
        const auto make_ta = [&] {
            return ta_t({prime(x) = v, prime(v) = -sin(x)}, {0.05, 1e-3},
                        kw::nt_events = {ta_t::nt_event_t(v, [&ev_action](ta_t &t, double, int) {
                            if (ev_action) {
                                auto action = std::move(ev_action);
                                ev_action = nullptr;
                                action(t);
                            }
                        })});
        };

        for (const auto &[fname, call] : nested_calls) {
            auto ta = make_ta();
            ev_action = call;
            REQUIRE_THROWS_MATCHES(ta.step(), std::runtime_error, busy_msg(fname));

            // The integrator is not busy any more.
            REQUIRE_NOTHROW(ta.step());
        }

        // An event callback invoked during a propagation.
        auto ta = make_ta();
        ev_action = [](ta_t &t) { t.step(); };
        REQUIRE_THROWS_MATCHES(ta.propagate_until(10.), std::runtime_error, busy_msg("step"));
        REQUIRE_NOTHROW(ta.propagate_until(20.));
    }

    // Step callbacks.
    {
        const auto make_ta = [&] { return ta_t({prime(x) = v, prime(v) = -sin(x)}, {0.05, 0.025}); };

        for (const auto &[fname, call] : nested_calls) {
            auto ta = make_ta();
            REQUIRE_THROWS_MATCHES(ta.propagate_until(
                                       10., kw::callback =
                                                [&call](ta_t &t) {
                                                    call(t);
                                                    return true;
                                                }),
                                   std::runtime_error, busy_msg(fname));

            // The integrator is not busy any more.
            REQUIRE_NOTHROW(ta.propagate_until(20.));
        }

        // The step callback in propagate_for() and propagate_grid().
        auto ta = make_ta();
        REQUIRE_THROWS_MATCHES(ta.propagate_for(
                                   10., kw::callback =
                                            [](ta_t &t) {
                                                t.step();
                                                return true;
                                            }),
                               std::runtime_error, busy_msg("step"));

        ta = make_ta();
        REQUIRE_THROWS_MATCHES(ta.propagate_grid(
                                   {0., 10.}, kw::callback =
                                                  [](ta_t &t) {
                                                      t.step();
                                                      return true;
                                                  }),
                               std::runtime_error, busy_msg("step"));

        // The pre_hook() of a step callback.
        ta = make_ta();
        REQUIRE_THROWS_MATCHES(ta.propagate_until(10., kw::callback = pre_hook_step_cb{}), std::runtime_error,
                               busy_msg("step"));
        REQUIRE_NOTHROW(ta.propagate_until(20.));

        // Copying and saving an integrator from within one of its own callbacks is allowed, and the copies are not
        // busy.
        ta = make_ta();
        REQUIRE_NOTHROW(ta.propagate_until(
            10., kw::callback = [](ta_t &t) {
                auto t_copy = t;
                t_copy.step();

                std::stringstream ss;
                {
                    boost::archive::binary_oarchive oa(ss);
                    oa << t;
                }
                ta_t t_load;
                {
                    boost::archive::binary_iarchive ia(ss);
                    ia >> t_load;
                }
                t_load.step();

                return false;
            }));

        // Deserialising into an integrator from within one of its own callbacks throws.
        ta = make_ta();
        std::stringstream ss;
        {
            boost::archive::binary_oarchive oa(ss);
            oa << ta;
        }
        REQUIRE_THROWS_MATCHES(
            ta.propagate_until(
                10., kw::callback =
                         [&ss](ta_t &t) {
                             boost::archive::binary_iarchive ia(ss);
                             ia >> t;
                             return true;
                         }),
            std::runtime_error,
            Message("Cannot deserialise into an integrator while the integrator is stepping/propagating"));
        REQUIRE_NOTHROW(ta.propagate_until(20.));

        // Copy-assigning to an integrator from within one of its own callbacks throws.
        ta = make_ta();
        const auto other = make_ta();
        REQUIRE_THROWS_MATCHES(
            ta.propagate_until(
                10., kw::callback =
                         [&other](ta_t &t) {
                             t = other;
                             return true;
                         }),
            std::runtime_error,
            Message("Cannot copy-assign to an integrator while the integrator is stepping/propagating"));
        REQUIRE_NOTHROW(ta.propagate_until(20.));
    }
}

// Test the operations allowed on a moved-from integrator: copy/move assignment, deserialisation and destruction.
TEST_CASE("moved-from")
{
    using ta_t = taylor_adaptive<double>;

    auto [x, v] = make_vars("x", "v");

    const auto other = ta_t({prime(x) = v, prime(v) = -sin(x)}, {0.05, 0.025});

    std::stringstream ss;
    {
        boost::archive::binary_oarchive oa(ss);
        oa << other;
    }

    // Copy assignment.
    auto ta = other;
    const auto ta2 = std::move(ta);
    ta = other;
    REQUIRE(ta.get_state() == other.get_state());
    REQUIRE(ta.get_time() == other.get_time());
    REQUIRE(std::get<0>(ta.step()) == taylor_outcome::success);

    // Deserialisation.
    const auto ta3 = std::move(ta);
    {
        boost::archive::binary_iarchive ia(ss);
        ia >> ta;
    }
    REQUIRE(ta.get_state() == other.get_state());
    REQUIRE(ta.get_time() == other.get_time());
    REQUIRE(std::get<0>(ta.step()) == taylor_outcome::success);

    // Move assignment.
    const auto ta4 = std::move(ta);
    ta = ta_t(other);
    REQUIRE(ta.get_state() == other.get_state());
    REQUIRE(ta.get_time() == other.get_time());
    REQUIRE(std::get<0>(ta.step()) == taylor_outcome::success);

    // Leave ta in the moved-from state, so that it is destroyed in that state.
    const auto ta5 = std::move(ta);
}

// Test case for a propagate callback changing the time coordinate
// in invalid ways.
TEST_CASE("bug prop_cb time")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    auto ta = taylor_adaptive({prime(x) = v, prime(v) = -x}, std::vector{0., 1.});

    REQUIRE_THROWS_MATCHES(
        ta.propagate_until(
            10., kw::callback =
                     [](auto &t) {
                         t.set_time(100.);

                         return true;
                     }),
        std::runtime_error,
        Message("Cannot invoke the function 'set_time()' while the integrator is stepping/propagating"));
}

// Handling of the state_vars and rhs members
TEST_CASE("state_vars rhs")
{
    auto [x, v] = make_vars("x", "v");

    auto rhs_x = v;
    auto rhs_v = -9.8 * sin(x);

    auto ta = taylor_adaptive<double>{{prime(x) = rhs_x, prime(v) = rhs_v}, std::vector<double>(2u, 0.)};

    // Check that the rhs has been shallow-copied.
    REQUIRE(std::get<func>(rhs_v.value()).get_ptr() == std::get<func>(ta.get_sys()[1].second.value()).get_ptr());

    // Test with copy too.
    auto ta2 = ta;

    REQUIRE(ta.get_sys() == ta2.get_sys());

    REQUIRE(std::get<func>(ta2.get_sys()[1].second.value()).get_ptr()
            == std::get<func>(ta.get_sys()[1].second.value()).get_ptr());

    auto ta3 = taylor_adaptive<double>{{{v, rhs_v}, {x, rhs_x}}, std::vector<double>(2u, 0.)};

    REQUIRE(std::get<func>(rhs_v.value()).get_ptr() == std::get<func>(ta3.get_sys()[0].second.value()).get_ptr());
}

TEST_CASE("taylor prod_to_div")
{
    auto [x, y] = make_vars("x", "y");

    {
        llvm_state s;

        auto ta = taylor_adaptive<double>{{{x, prod({3_dbl, pow(y, -1_dbl), pow(x, -1.5_dbl)})}, {y, x}},
                                          std::vector<double>(2u, 0.)};

        const auto &dc = ta.get_decomposition();

        REQUIRE(dc.size() == 7u);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::div_impl>() != nullptr;
                              })
                == 1);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::pow_impl>() != nullptr;
                              })
                == 1);

        for (const auto &[ex, _] : dc) {
            if (std::holds_alternative<func>(ex.value())
                && std::get<func>(ex.value()).extract<detail::pow_impl>() != nullptr) {
                REQUIRE(is_negative(std::get<number>(std::get<func>(ex.value()).args()[1].value())));
            }
        }
    }

    {
        llvm_state s;

        auto ta = taylor_adaptive<double>{{prime(x) = prod({3_dbl, pow(y, -1_dbl), pow(x, -1.5_dbl)}), prime(y) = x},
                                          std::vector<double>(2u, 0.)};

        const auto &dc = ta.get_decomposition();

        REQUIRE(dc.size() == 7u);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::div_impl>() != nullptr;
                              })
                == 1);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::pow_impl>() != nullptr;
                              })
                == 1);

        for (const auto &[ex, _] : dc) {
            if (std::holds_alternative<func>(ex.value())
                && std::get<func>(ex.value()).extract<detail::pow_impl>() != nullptr) {
                REQUIRE(is_negative(std::get<number>(std::get<func>(ex.value()).args()[1].value())));
            }
        }
    }
}

TEST_CASE("taylor sum_to_sub")
{
    auto [x, y] = make_vars("x", "y");

    {
        llvm_state s;

        auto ta = taylor_adaptive<double>{{{x, sum({1_dbl, prod({-1_dbl, x}), prod({-1_dbl, y})})}, {y, x}},
                                          std::vector<double>(2u, 0.)};

        const auto &dc = ta.get_decomposition();

        REQUIRE(dc.size() == 6u);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::sum_impl>() != nullptr;
                              })
                == 1);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::sub_impl>() != nullptr;
                              })
                == 1);
    }

    {
        llvm_state s;

        auto ta = taylor_adaptive<double>{{prime(x) = sum({1_dbl, prod({-1_dbl, x}), prod({-1_dbl, y})}), prime(y) = x},
                                          std::vector<double>(2u, 0.)};

        const auto &dc = ta.get_decomposition();

        REQUIRE(dc.size() == 6u);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::sum_impl>() != nullptr;
                              })
                == 1);
        REQUIRE(std::count_if(dc.begin(), dc.end(),
                              [](const auto &p) {
                                  const auto &ex = p.first;
                                  return std::holds_alternative<func>(ex.value())
                                         && std::get<func>(ex.value()).template extract<detail::sub_impl>() != nullptr;
                              })
                == 1);
    }
}

TEST_CASE("ode validate")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    REQUIRE_THROWS_MATCHES((taylor_adaptive<double>{std::vector<std::pair<expression, expression>>{}, {0.05, 0.025}}),
                           std::invalid_argument, Message("Cannot integrate a system of zero equations"));
    REQUIRE_THROWS_MATCHES((taylor_adaptive<double>{{prime("__foo"_var) = 5_dbl}, {0.05, 0.025}}),
                           std::invalid_argument,
                           Message("Invalid system of differential equations detected: the variable '__foo' "
                                   "appears in the left-hand side, but variables beginning with '__' are reserved "
                                   "for internal use"));
    REQUIRE_THROWS_MATCHES((taylor_adaptive<double>{{prime(x) = 5_dbl, prime(x) = 5_dbl}, {0.05, 0.025}}),
                           std::invalid_argument,
                           Message("Invalid system of differential equations detected: the variable 'x' "
                                   "appears in the left-hand side twice"));
    REQUIRE_THROWS_MATCHES((taylor_adaptive<double>{{{par[0], 5_dbl}, prime(x) = 5_dbl}, {0.05, 0.025}}),
                           std::invalid_argument,
                           Message("Invalid system of differential equations detected: the "
                                   "left-hand side contains the expression 'p0', which is not a variable"));
    REQUIRE_THROWS_MATCHES((taylor_adaptive<double>{{prime(x) = v}, {0.05, 0.025}}), std::invalid_argument,
                           Message("Invalid system of differential equations detected: the variable 'v' "
                                   "appears in the right-hand side but not in the left-hand side"));
    REQUIRE_THROWS_MATCHES(
        (taylor_adaptive<double>{
            {prime(x) = 3_dbl}, {0.05, 0.025}, kw::nt_events = {nt_event<double>{v, [](auto &&...) {}}}}),
        std::invalid_argument,
        Message("Invalid system of differential equations detected: an event function contains the variable 'v', "
                "which is not a state variable"));
    REQUIRE_THROWS_MATCHES(
        (taylor_adaptive<double>{{prime(x) = 3_dbl}, {0.05, 0.025}, kw::t_events = {t_event<double>{v}}}),
        std::invalid_argument,
        Message("Invalid system of differential equations detected: an event function contains the variable 'v', "
                "which is not a state variable"));
}

TEST_CASE("invalid initial state")
{
    using Catch::Matchers::Message;

    auto [x, v] = make_vars("x", "v");

    REQUIRE_THROWS_MATCHES(
        (taylor_adaptive<double>{{prime(x) = v, prime(v) = -x}, {0.05}}), std::invalid_argument,
        Message("Inconsistent sizes detected in the initialization of an adaptive Taylor "
                "integrator: the state vector has a dimension of 1, while the number of equations is 2"));
}

TEST_CASE("empty init state")
{
    const auto dyn = model::pendulum();

    {
        auto ta = taylor_adaptive<double>{dyn};
        REQUIRE(ta.get_state() == std::vector{0., 0.});
    }

    {
        auto ta = taylor_adaptive<double>{var_ode_sys(dyn, var_args::vars)};
        REQUIRE(ta.get_state() == std::vector{0.0, 0.0, 1.0, 0.0, 0.0, 1.0});
    }
}

// A test to check that the llvm_state kwargs are correctly propagated.
TEST_CASE("llvm_state kwargs propagate")
{
    const auto dyn = model::pendulum();

    auto ta = taylor_adaptive<double>{dyn, kw::fast_math = true};
    REQUIRE(std::get<0>(ta.get_llvm_state()).fast_math());

    ta = taylor_adaptive<double>{dyn, kw::fast_math = true, kw::compact_mode = true};
    REQUIRE(std::get<1>(ta.get_llvm_state()).fast_math());
}
