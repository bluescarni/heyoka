// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include <heyoka/config.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <boost/numeric/conversion/cast.hpp>

#include <fmt/format.h>

#if defined(HEYOKA_HAVE_REAL128)

#include <mp++/real128.hpp>

#endif

#include <mp++/real.hpp>

#include <heyoka/continuous_output.hpp>
#include <heyoka/detail/aligned_vector.hpp>
#include <heyoka/detail/dfloat.hpp>
#include <heyoka/detail/ed_data.hpp>
#include <heyoka/detail/llvm_helpers.hpp>
#include <heyoka/detail/logging_impl.hpp>
#include <heyoka/detail/num_utils.hpp>
#include <heyoka/detail/poly_ival.hpp>
#include <heyoka/detail/safe_integer.hpp>
#include <heyoka/detail/ta_jit_data.hpp>
#include <heyoka/detail/taylor_adaptive_i_data.hpp>
#include <heyoka/detail/taylor_common.hpp>
#include <heyoka/detail/taylor_deduce_cooldown.hpp>
#include <heyoka/detail/visibility.hpp>
#include <heyoka/detail/vsys_data.hpp>
#include <heyoka/expression.hpp>
#include <heyoka/find_real_poly_roots.hpp>
#include <heyoka/kw.hpp>
#include <heyoka/llvm_state.hpp>
#include <heyoka/s11n.hpp>
#include <heyoka/step_callback.hpp>
#include <heyoka/supported_fp_type.hpp>
#include <heyoka/taylor.hpp>

// NOTE: these are helper macros to reduce typing when accessing the data members of i_data.
#define HEYOKA_TAYLOR_REF_FROM_I_DATA(name) [[maybe_unused]] auto &name = m_i_data->name
#define HEYOKA_TAYLOR_CREF_FROM_I_DATA(name) [[maybe_unused]] const auto &name = m_i_data->name
// NOTE: this one is used to fetch a copy instead of a reference, and it is supposed to be used only with primitive
// datatypes.
#define HEYOKA_TAYLOR_COPY_FROM_I_DATA(name)                                                                           \
    [[maybe_unused]] const auto name = m_i_data->name;                                                                 \
    static_assert(std::is_arithmetic_v<std::remove_const_t<decltype(name)>>)

HEYOKA_BEGIN_NAMESPACE

namespace detail
{

template <typename T, typename Derived>
void taylor_adaptive_base<T, Derived>::save(boost::archive::binary_oarchive &, unsigned) const
{
}

template <typename T, typename Derived>
void taylor_adaptive_base<T, Derived>::load(boost::archive::binary_iarchive &, unsigned)
{
}

template <typename Derived>
void taylor_adaptive_base<mppp::real, Derived>::save(boost::archive::binary_oarchive &ar, unsigned) const
{
    ar << m_prec;
}

template <typename Derived>
void taylor_adaptive_base<mppp::real, Derived>::load(boost::archive::binary_iarchive &ar, unsigned)
{
    ar >> m_prec;
}

template <typename Derived>
mpfr_prec_t taylor_adaptive_base<mppp::real, Derived>::get_prec() const
{
    assert(m_prec >= mppp::real_prec_min() && m_prec <= mppp::real_prec_max());

    return m_prec;
}

// Helper to check that the integrator data is consistent with
// the precision. To be used at the end of construction or before using
// the integrator data (e.g., in step(), propagate(), etc.).
template <typename Derived>
void taylor_adaptive_base<mppp::real, Derived>::data_prec_check() const
{
    const auto *dthis = static_cast<const Derived *>(this);

    const auto prec = get_prec();

    // Time, tolerance, Taylor coefficients, m_last_h, dense output
    // are all supposed to maintain the original precision after construction.
    assert(dthis->m_i_data->m_time.hi.get_prec() == prec);
    assert(dthis->m_i_data->m_time.lo.get_prec() == prec);
    assert(dthis->m_i_data->m_tol.get_prec() == prec);
    assert(std::all_of(dthis->m_i_data->m_tc.begin(), dthis->m_i_data->m_tc.end(),
                       [prec](const auto &x) { return x.get_prec() == prec; }));
    assert(dthis->m_i_data->m_last_h.get_prec() == prec);
    assert(std::all_of(dthis->m_i_data->m_d_out.begin(), dthis->m_i_data->m_d_out.end(),
                       [prec](const auto &x) { return x.get_prec() == prec; }));

#if !defined(NDEBUG)

    // The data in vsys_data is supposed to be set up correctly once and for all.
    if (dthis->is_variational()) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        assert(std::ranges::all_of(dthis->m_i_data->m_vsys_data->m_tm_output,
                                   [prec](const auto &x) { return x.get_prec() == prec; }));
    }

    // Same goes for the event detection jet data, if present.
    const auto &ed_data = dthis->m_i_data->m_ed_data;
    if (ed_data) {
        assert(std::ranges::all_of(ed_data->m_ev_jet, [prec](const auto &x) { return x.get_prec() == prec; }));
    }

#endif

    // State, pars can be changed by the user and thus need to be checked.
    for (const auto &x : dthis->m_i_data->m_state) {
        if (x.get_prec() != prec) {
            throw std::invalid_argument(fmt::format("A state variable with precision {} was detected in the state "
                                                    "vector: this is incompatible with the integrator precision of {}",
                                                    x.get_prec(), prec));
        }
    }

    for (const auto &x : dthis->m_i_data->m_pars) {
        if (x.get_prec() != prec) {
            throw std::invalid_argument(fmt::format("A value with precision {} was detected in the parameter "
                                                    "vector: this is incompatible with the integrator precision of {}",
                                                    x.get_prec(), prec));
        }
    }
}

} // namespace detail

template <supported_fp_type T>
taylor_adaptive<T>::taylor_adaptive(private_ctor_t, llvm_state s)
    : m_i_data(std::make_unique<detail::taylor_adaptive_i_data<T>>(std::move(s)))
{
}

template <supported_fp_type T>
void taylor_adaptive<T>::finalise_ctor_impl(sys_t vsys, std::vector<T> state,
                                            // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                                            std::optional<T> time, std::optional<T> tol, const bool high_accuracy,
                                            const bool compact_mode, std::vector<T> pars, std::vector<t_event_t> tes,
                                            std::vector<nt_event_t> ntes, const bool parallel_mode,
                                            [[maybe_unused]] std::optional<long long> prec, const bool parjit)
{
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_state);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_pars);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_high_accuracy);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_compact_mode);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_time);
    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_ta_jit_data);
    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_tplt_state);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_tc);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_tol);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_d_out);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_dim);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_dc);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_order);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_vsys);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_vsys_data);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_tape_sa);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_cm_tape);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_ed_data);

    auto &m_llvm_state = m_ta_jit_data->m_llvm_state;
    auto &m_d_out_f = m_ta_jit_data->m_d_out_f;

    // NOTE: this must hold because tol == 0 is interpreted
    // as undefined in finalise_ctor().
    assert(!tol || *tol != 0);

    using std::isfinite;

    // Are we constructing a variational integrator?
    const auto is_variational = (vsys.index() == 1u);

    // Fetch the ODE system.
    const auto &sys = is_variational ? std::get<1>(vsys).get_sys() : std::get<0>(vsys);

    // Validate it.
    // NOTE: in a variational ODE sys, we already validated the original equations,
    // and the variational equations should not be in need of validation.
    // However, *in principle*, something could have gone wrong during the computation of the
    // variational equations (i.e., a malformed gradient() implementation somewhere in a
    // user-defined function injecting variables whose names begin with "∂"). Hence,
    // just re-validate for peace of mind.
    validate_ode_sys(sys, tes, ntes);

    // Setup the m_prec data member for multiprecision integrations.
    if constexpr (std::same_as<T, mppp::real>) {
        if (!prec && state.empty()) [[unlikely]] {
            throw std::invalid_argument("A multiprecision integrator can be initialised with an empty state vector "
                                        "only if the desired precision is explicitly passed to the constructor (we "
                                        "cannot deduce the desired precision from an empty state vector)");
        }

        // The precision is either passed by the user or automatically inferred from the (nonempty) state vector.
        this->m_prec = prec ? boost::numeric_cast<mpfr_prec_t>(*prec) : state[0].get_prec();
    }

    // Fetch the original number of equations/state variables.
    const auto n_orig_sv = is_variational ? std::get<1>(vsys).get_n_orig_sv()
                                          : boost::numeric_cast<std::uint32_t>(std::get<0>(vsys).size());
    // NOTE: this is ensured by validate_ode_sys().
    assert(n_orig_sv != 0u);

    // Zero init the state vector, if empty.
    if (state.empty()) {
        // NOTE: we will perform further initialisation for the variational quantities
        // at a later stage, if needed.

        if constexpr (std::same_as<T, mppp::real>) {
            state.resize(boost::numeric_cast<decltype(state.size())>(n_orig_sv),
                         mppp::real{mppp::real_kind::zero, this->get_prec()});
        } else {
            state.resize(boost::numeric_cast<decltype(state.size())>(n_orig_sv));
        }
    } else {
        if constexpr (std::same_as<T, mppp::real>) {
            // The user passed in a non-empty multiprecision state. We need
            // to either enforce the desired precision, or to check that the
            // values in the state have all the same precision.
            if (prec) {
                // If the user explicitly specifies a precision, enforce that precision
                // on the state vector.
                // NOTE: if the user specifies an invalid precision, we are sure
                // here that an exception will be thrown: state is not empty
                // and prec_round() will check the input precision value.
                for (auto &val : state) {
                    // NOTE: use directly this->m_prec in order to avoid
                    // triggering an assertion in get_prec() if a bogus
                    // prec value was provided by the user.
                    val.prec_round(this->m_prec);
                }
            } else {
                // If the precision is automatically deduced, ensure that
                // the same precision is used for all initial values.
                // NOTE: the automatically-deduced precision will be a valid one,
                // as it is taken from a valid mppp::real (i.e., state[0]).
                if (std::any_of(state.begin() + 1, state.end(),
                                [this](const auto &val) { return val.get_prec() != this->get_prec(); })) {
                    throw std::invalid_argument(fmt::format(
                        "The precision deduced automatically from the initial state vector in a multiprecision "
                        "adaptive Taylor integrator is {}, but one or more values with a different precision were "
                        "detected in the state vector",
                        this->get_prec()));
                }
            }
        }
    }

    // NOTE: at this point, state must be a non-empty vector.
    assert(!state.empty());

    // Assign the state.
    m_state = std::move(state);

    // Check the input state size.
    // NOTE: keep track of whether or not we need to automatically setup the initial
    // conditions in a variational integrator. This is needed because we need
    // to delay the automatic ic setup for the derivatives wrt the initial time until
    // after we have correctly set up state, pars and time in the integrator.
    bool auto_ic_setup = false;
    if (m_state.size() != sys.size()) {
        if (is_variational) {
            // NOLINTNEXTLINE(readability-inconsistent-ifelse-braces)
            if (m_state.size() == n_orig_sv) [[likely]] {
                // Automatic setup of the initial conditions for the derivatives wrt
                // variables and parameters.
                detail::setup_variational_ics_varpar(m_state, std::get<1>(vsys), 1);
                auto_ic_setup = true;
            } else {
                throw std::invalid_argument(fmt::format(
                    "Inconsistent sizes detected in the initialization of a variational adaptive Taylor "
                    "integrator: the state vector has a dimension of {}, while the total number of equations is {}. "
                    "The size of the state vector must be equal either to the total number of equations, or to the "
                    "number of original (i.e., non-variational) equations, which for this system is {}",
                    m_state.size(), sys.size(), n_orig_sv));
            }
            // NOLINTNEXTLINE(readability-inconsistent-ifelse-braces)
        } else [[unlikely]] {
            throw std::invalid_argument(
                fmt::format("Inconsistent sizes detected in the initialization of an adaptive Taylor "
                            "integrator: the state vector has a dimension of {}, while the number of equations is {}",
                            m_state.size(), sys.size()));
        }
    }

    // Init the time.
    if (time) {
        if constexpr (std::is_same_v<T, mppp::real>) {
            // NOTE: enforce the correct precision for mppp::real.
            m_time = detail::dfloat<T>(mppp::real{std::move(*time), this->get_prec()});
        } else {
            m_time = detail::dfloat<T>(std::move(*time));
        }
    } else {
        if constexpr (std::is_same_v<T, mppp::real>) {
            m_time = detail::dfloat<T>(mppp::real{mppp::real_kind::zero, this->get_prec()});
        } else {
            m_time = detail::dfloat<T>(static_cast<T>(0));
        }
    }

    // Compute the total number of params, including the rhs and the event functions.
    const auto tot_n_pars = detail::tot_n_pars_in_ode_sys(sys, tes, ntes);

    // Check/setup pars.
    if (pars.empty()) {
        if constexpr (std::same_as<T, mppp::real>) {
            // For mppp::real, ensure that the parameter
            // values all have the inferred precision.
            pars.resize(boost::numeric_cast<decltype(pars.size())>(tot_n_pars),
                        mppp::real{mppp::real_kind::zero, this->get_prec()});
        } else {
            pars.resize(boost::numeric_cast<decltype(pars.size())>(tot_n_pars));
        }
        // NOLINTNEXTLINE(readability-inconsistent-ifelse-braces)
    } else if (pars.size() != tot_n_pars) [[unlikely]] {
        throw std::invalid_argument(fmt::format(
            "Invalid number of parameter values passed to the constructor of an adaptive "
            "Taylor integrator: {} parameter value(s) were passed, but the ODE system contains {} parameter(s)",
            pars.size(), tot_n_pars));
    }

    // Assign the parameter values.
    m_pars = std::move(pars);

    // Enforce the correct precision for mppp::real.
    // NOTE: this is redundant in case pars was originally empty,
    // but let us keep it like this in order not to complicate further
    // the logic.
    if constexpr (std::same_as<T, mppp::real>) {
        for (auto &val : m_pars) {
            val.prec_round(this->get_prec());
        }
    }

    // High accuracy and compact mode flags.
    m_high_accuracy = high_accuracy;
    m_compact_mode = compact_mode;

    // Check the tolerance value.
    if (tol && (!isfinite(*tol) || *tol < 0)) {
        throw std::invalid_argument(fmt::format(
            "The tolerance in an adaptive Taylor integrator must be finite and positive, but it is {} instead", *tol));
    }

    // Check the consistency of parallel vs compact mode.
    if (parallel_mode && !compact_mode) {
        throw std::invalid_argument("Parallel mode can be activated only in conjunction with compact mode");
    }

    // Store the tolerance.
    if (tol) {
        m_tol = std::move(*tol);
    } else {
        m_tol = detail::num_eps_like(m_state[0]);
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        // Force the tolerance to have the inferred precision.
        // NOTE: this is important as in taylor_add_adaptive_step*()
        // we use the tolerance value to infer the internal type.
        m_tol.prec_round(this->get_prec());
    }

    // Store the dimension of the system.
    m_dim = boost::numeric_cast<std::uint32_t>(sys.size());

    // Do we have events?
    const auto with_events = !tes.empty() || !ntes.empty();

    // Determine the order from the tolerance.
    m_order = detail::taylor_order_from_tol(m_tol);

    // Determine the external fp type.
    auto *ext_fp_t = detail::to_external_llvm_type<T>(std::get<0>(m_llvm_state).context());

    // Determine the internal fp type.
    // NOTE: in case of mppp::real, we ensured earlier that the tolerance value
    // has the correct precision, so that internal_llvm_type_like() will yield the correct internal type.
    auto *fp_t = detail::internal_llvm_type_like(std::get<0>(m_llvm_state), m_tol);

    // The state(s) which will be returned by the construction of the stepper function.
    // If we are not in compact mode, this vector will remain empty.
    std::vector<llvm_state> states;

    // Add the stepper function.
    if (with_events) {
        std::vector<expression> ee;
        ee.reserve(boost::safe_numerics::safe<decltype(ee.size())>(tes.size()) + ntes.size());
        for (const auto &ev : tes) {
            ee.push_back(ev.get_expression());
        }
        for (const auto &ev : ntes) {
            ee.push_back(ev.get_expression());
        }

        std::tie(m_dc, m_tape_sa, states) = detail::taylor_add_adaptive_step_with_events(
            std::get<0>(m_llvm_state), fp_t, "step_e", sys, 1, compact_mode, ee, high_accuracy, parallel_mode, m_order);
    } else {
        std::tie(m_dc, m_tape_sa, states)
            = detail::taylor_add_adaptive_step(std::get<0>(m_llvm_state), ext_fp_t, fp_t, "step", sys, 1, high_accuracy,
                                               compact_mode, parallel_mode, m_order);
    }

    // Log runtimes in trace mode.
    spdlog::stopwatch sw;

    // Add the function for the computation of the dense output.
    // NOTE: in compact mode, the dense output function will be added to the main state.
    detail::taylor_add_d_out_function(std::get<0>(m_llvm_state), fp_t, m_dim, m_order, 1, high_accuracy);

    detail::get_logger()->trace("Taylor dense output runtime: {}", sw);
    sw.reset();

    // Run the jit compilation.
    if (compact_mode) {
        // Add the main state to the list of states.
        states.push_back(std::move(std::get<0>(m_llvm_state)));

        // Reverse the list of states so that we start with the
        // compilation of the main state first, which may be bigger.
        std::ranges::reverse(states);

        // Create the multi state and assign it.
        m_llvm_state = llvm_multi_state(std::move(states), parjit);

        // Compile.
        std::get<1>(m_llvm_state).compile();

        // Create the storage for the tape of derivatives.
        const auto [sz, al] = m_tape_sa;
        m_cm_tape = detail::aligned_vector<std::byte>(detail::aligned_allocator<std::byte>(al));
        m_cm_tape.resize(boost::numeric_cast<decltype(m_cm_tape.size())>(sz));
    } else {
        std::get<0>(m_llvm_state).compile();
    }

    detail::get_logger()->trace("Taylor LLVM compilation runtime: {}", sw);

    // Fetch the stepper.
    assign_stepper(with_events);

    // Fetch the function to compute the dense output.
    m_d_out_f = std::visit(
        [](auto &s) { return reinterpret_cast<detail::ta_jit_data<T>::d_out_f_t>(s.jit_lookup("d_out_f")); },
        m_llvm_state);

    // Setup the vector for the Taylor coefficients.
    using su32_t = boost::safe_numerics::safe<std::uint32_t>;
    if constexpr (std::is_same_v<T, mppp::real>) {
        // NOTE: ensure the Taylor coefficients are all generated
        // with the inferred precision.
        m_tc.resize(m_state.size() * (su32_t(m_order) + 1), mppp::real{mppp::real_kind::zero, this->get_prec()});
    } else {
        m_tc.resize(m_state.size() * (su32_t(m_order) + 1));
    }

    // Setup the vector for the dense output.
    if constexpr (std::is_same_v<T, mppp::real>) {
        // NOTE: ensure the values are all generated with the inferred precision.
        m_d_out.resize(m_state.size(), mppp::real{mppp::real_kind::zero, this->get_prec()});
    } else {
        m_d_out.resize(m_state.size());
    }

    // Init the event data structure if needed.
    //
    // NOTE: in principle this can be done in parallel with the rest of the constructor, once we have m_order/m_dim and
    // we are done using tes/ntes.
    if (with_events) {
        m_ed_data = std::make_unique<detail::ed_data<T>>(m_tplt_state, std::move(tes), std::move(ntes), m_order, m_dim,
                                                         m_state[0]);
    }

    if (auto_ic_setup) {
        // Finish the automatic setup of the ics for a variational
        // integrator.
        detail::setup_variational_ics_t0(m_tplt_state, m_state, m_pars, &m_time.hi, std::get<1>(vsys), 1,
                                         m_high_accuracy);
    }

    if (is_variational) {
        if constexpr (std::is_same_v<T, mppp::real>) {
            m_vsys_data
                = std::make_unique<detail::vsys_data<T>>(std::get<1>(vsys), static_cast<long long>(this->get_prec()),
                                                         m_tplt_state, 1, high_accuracy, compact_mode, parjit);
        } else {
            m_vsys_data = std::make_unique<detail::vsys_data<T>>(std::get<1>(vsys), 0, m_tplt_state, 1, high_accuracy,
                                                                 compact_mode, parjit);
        }
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        // Fix the precision of m_last_h, which was inited from '0'.
        m_i_data->m_last_h.prec_round(this->get_prec());

#if !defined(NDEBUG)

        // Run the precision check on the integrator data.
        // NOTE: run it only in debug mode since at this point
        // we should be sure all internal data has the correct precision.
        this->data_prec_check();

#endif
    }

    // Move vsys in.
    m_vsys = std::move(vsys);
}

template <supported_fp_type T>
taylor_adaptive<T>::taylor_adaptive() noexcept = default;

template <supported_fp_type T>
taylor_adaptive<T>::taylor_adaptive(const taylor_adaptive &other)
    : base_t(static_cast<const base_t &>(other)),
      m_i_data(std::make_unique<detail::taylor_adaptive_i_data<T>>(*other.m_i_data))
{
}

template <supported_fp_type T>
taylor_adaptive<T>::taylor_adaptive(taylor_adaptive &&) noexcept = default;

template <supported_fp_type T>
taylor_adaptive<T> &taylor_adaptive<T>::operator=(const taylor_adaptive &other)
{
    if (this != &other) [[likely]] {
        if (m_i_data && m_i_data->m_busy) [[unlikely]] {
            throw std::runtime_error(
                "Cannot copy-assign to an integrator while the integrator is stepping/propagating");
        }

        *this = taylor_adaptive(other);
    }

    return *this;
}

template <supported_fp_type T>
taylor_adaptive<T> &taylor_adaptive<T>::operator=(taylor_adaptive &&) noexcept = default;

template <supported_fp_type T>
taylor_adaptive<T>::~taylor_adaptive() = default;

template <supported_fp_type T>
bool taylor_adaptive<T>::is_variational() const noexcept
{
    return m_i_data->m_vsys.index() == 1u;
}

template <supported_fp_type T>
// NOLINTNEXTLINE(bugprone-exception-escape)
std::uint32_t taylor_adaptive<T>::get_n_orig_sv() const noexcept
{
    return is_variational() ? std::get<1>(m_i_data->m_vsys).get_n_orig_sv() : m_i_data->m_dim;
}

// NOTE: the save/load patterns mimic the copy constructor logic.
template <supported_fp_type T>
template <typename Archive>
void taylor_adaptive<T>::save_impl(Archive &ar, unsigned) const
{
    ar << boost::serialization::base_object<detail::taylor_adaptive_base<T, taylor_adaptive>>(*this);
    ar << m_i_data;
}

template <supported_fp_type T>
template <typename Archive>
void taylor_adaptive<T>::load_impl(Archive &ar, unsigned version)
{
    // LCOV_EXCL_START
    if (version < static_cast<unsigned>(boost::serialization::version<taylor_adaptive<T>>::type::value)) [[unlikely]] {
        throw std::invalid_argument(fmt::format("Unable to load a taylor_adaptive integrator: "
                                                "the archive version ({}) is too old",
                                                version));
    }
    // LCOV_EXCL_STOP

    // Check the busy flag.
    if (m_i_data && m_i_data->m_busy) [[unlikely]] {
        throw std::runtime_error("Cannot deserialise into an integrator while the integrator is stepping/propagating");
    }

    try {
        ar >> boost::serialization::base_object<detail::taylor_adaptive_base<T, taylor_adaptive>>(*this);
        ar >> m_i_data;

        // Recover the stepper.
        //
        // NOTE: Boost serialisation tracks shared_ptr instances - if multiple integrators sharing the same
        // m_ta_jit_data are serialised into the same archive, upon deserialisation Boost will deserialise the object
        // once and give all integrators a shared_ptr to the same instance. Each integrator's load path will then
        // redundantly re-assign the same function pointers to the same object. This is harmless because Boost
        // deserialisation is strictly sequential (so no thread-safety concerns) and the re-assigned values are
        // identical.
        assign_stepper(static_cast<bool>(m_i_data->m_ed_data));
        // LCOV_EXCL_START
    } catch (...) {
        // Reset to def-cted state in case of exceptions.
        *this = taylor_adaptive{};

        throw;
    }
    // LCOV_EXCL_STOP
}

template <supported_fp_type T>
void taylor_adaptive<T>::save(boost::archive::binary_oarchive &ar, unsigned v) const
{
    save_impl(ar, v);
}

template <supported_fp_type T>
void taylor_adaptive<T>::load(boost::archive::binary_iarchive &ar, unsigned v)
{
    load_impl(ar, v);
}

namespace detail
{

namespace
{

// Small shared helper to check the busy flag and throw if necessary.
void taylor_adaptive_check_busy(const bool busy, const std::string_view name)
{
    if (busy) [[unlikely]] {
        throw std::runtime_error(
            fmt::format("Cannot invoke the function '{}()' while the integrator is stepping/propagating", name));
    }
}

} // namespace

} // namespace detail

template <supported_fp_type T>
detail::busy_guard taylor_adaptive<T>::make_busy_guard(const std::string_view name)
{
    assert(m_i_data);

    detail::taylor_adaptive_check_busy(m_i_data->m_busy, name);

    return detail::busy_guard(m_i_data->m_busy);
}

namespace detail
{

namespace
{

// Helper to perform event detection across steps.
//
// Event detection within an integration step is performed on a Taylor series approximation of the event function g(t).
// Across contiguous steps, such a piecewise Taylor series representation is not continuous, which can lead to events
// being missed when they trigger close to a step boundary (i.e., g(t) has a zero in the neighbourhood of the step
// boundary but the Taylor series approximations on either side of the boundary have no zeroes). Such occurrences can be
// detected by tracking the sign of the event function across steps: if a sign change is detected, we flag an event at
// the boundary.
//
// 'forward' is true for an integration forward in time, false otherwise. 'h' is the (signed) timestep size (positive
// for forward integration, negative for backward integration). 'edd' is the ed_data instance for the integrator.
// 'ev_begin' is the index in edd.m_ev_jet where the Taylor coefficients for the event functions begin. 'order' is the
// order of the Taylor series.
//
// This function will record in edd cross-step events, adding them to the results of in-step event detection (which is
// assumed to have already taken place). Cross-step detection is performed only for the events whose cross-step flag is
// enabled.
void taylor_adaptive_detect_cross_step_events(const bool forward, const auto &h, auto &edd, const auto ev_begin,
                                              const auto order)
{
    using std::abs;

    if (h == 0) {
        // Nothing to do if h is zero. In such case, no event detection must take place.
        return;
    }

    assert((h > 0) == forward);

    // Cache the number of terminal events.
    const auto n_tes = edd.m_tes.size();

    // Check for sign changes between the previous step and the current step for all events.
    const auto &ev_signs_end_step = edd.m_ev_signs_end_step;
    for (decltype(ev_signs_end_step.size()) idx = 0; idx < ev_signs_end_step.size(); ++idx) {
        // Check whether cross-step tracking is enabled for the current event. If it is not, continue to the next event.
        if (taylor_skip_event_cross_step(edd, n_tes, idx)) {
            continue;
        }

        using enum event_sign_end_step;

        const auto prev_sign = ev_signs_end_step[idx];
        if (prev_sign == unknown) {
            // The previous sign is unknown, there's nothing we can do.
            continue;
        }

        // Fetch the constant coefficient of the current Taylor series of the event. This gives us exactly the sign of
        // the Taylor series of the event function at the beginning of the step.
        const auto &cf0 = edd.m_ev_jet[ev_begin + idx * (order + 1u)];
        if (cf0 == 0) {
            // NOTE: if the event function is zero at the beginning of the step, the root at t = 0 has been handled
            // already by detect_events(). No need to report it here.
            continue;
        }

        // Check if a sign change occurred.
        //
        // NOTE: recall that prev_sign is the sign of the Taylor polynomial of the event function evaluated at the end
        // prev_h of the previous step (except for the special case of a timestep clamped by a terminal event, in which
        // case the prev_sign of that terminal event is forcibly set to zero - see
        // taylor_adaptive_update_ev_signs_end_step()). Strictly speaking, prev_h does not belong to the previous step,
        // as steps are half-open intervals. Since we are dealing with polynomials, the sign at prev_h is identical to
        // the sign in the left/right neighbourhood of prev_h, except if prev_h is a root. In such a case, in order to
        // detect a genuine sign change across steps we would need additional information about the behaviour of the
        // polynomial around prev_h.
        //
        // What we do here instead is to flag a sign change unconditionally if prev_h is a root. This is necessary in
        // order not to miss genuine sign changes at prev_h. E.g., the polynomial at the previous step is negative in
        // the entire step and goes to zero at prev_h, while the polynomial at the beginning of the current step is
        // positive: in-step root finding cannot detect such a root, neither in the previous step (as prev_h does not
        // belong to it) nor in the current step (as cf0 is nonzero).
        //
        // On the other hand, flagging unconditionally can lead to misreporting a root. For instance, the polynomial at
        // the previous step is positive in the entire step and goes to zero at prev_h, while the polynomial at the
        // beginning of the current step is also positive. In this scenario, technically speaking we cannot claim to
        // have identified a root, since the piecewise Taylor series approximation of the event function is never zero.
        // This will be however a quasi-root, in the sense that the value of the event function gets arbitrarily close
        // to zero towards the end of the previous step, so this is consistent with the general idea that our root
        // finding approach may produce false positives for which the event function is nevertheless very close to zero.
        // Note also that with a root at prev_h, in-step root finding during the previous step very likely already
        // flagged this root, in which case the root is reported twice.
        const auto positive_cf0 = (cf0 > 0);
        if ((prev_sign == zero) || (positive_cf0 != (prev_sign == positive))) {
            // Sign change detected. The event is reported at the beginning of the step (t = 0). Its direction is the
            // sign of cf0, flipped when integrating backwards in time.
            const auto d_sgn = (positive_cf0 == forward) ? 1 : -1;

            // NOTE: idx and the event indices fit in 32-bit unsigned ints (see the size checks in the constructor of
            // ed_data).
            if (idx < n_tes) {
                // Terminal event.
                if (const auto &cd = edd.m_te_cooldowns[idx]) {
                    // The terminal event is on cooldown. Compute the absolute value of the remaining cooldown time at
                    // the trigger time (i.e., beginning of the step).
                    const auto lb = forward ? (cd->second - cd->first) : (cd->second + cd->first);

                    // NOTE: the event is meant to be added at the beginning of the step, if there's cooldown time
                    // remaining we must skip it. This mirrors the [0, lb) exclusion applied to roots by
                    // detect_events().
                    if (lb > 0) {
                        continue;
                    }
                }

                // Fetch and check the direction.
                const auto dir = edd.m_tes[idx].get_direction();
                if (dir == event_direction::any || static_cast<event_direction>(d_sgn) == dir) {
                    // NOTE: the derivative of the event function at t = 0 is the order-1 Taylor coefficient. It is
                    // needed for the automatic deduction of the cooldown.
                    edd.m_d_tes.emplace_back(static_cast<std::uint32_t>(idx), num_zero_like(h), d_sgn,
                                             abs(edd.m_ev_jet[ev_begin + idx * (order + 1u) + 1u]));
                }
            } else {
                // Non-terminal event.
                const auto nte_idx = idx - n_tes;

                // Fetch and check the direction.
                const auto dir = edd.m_ntes[nte_idx].get_direction();
                if (dir == event_direction::any || static_cast<event_direction>(d_sgn) == dir) {
                    edd.m_d_ntes.emplace_back(static_cast<std::uint32_t>(nte_idx), num_zero_like(h), d_sgn);
                }
            }
        }
    }
}

// Helper to update the signs of the Taylor series of the event functions at the end of an integration step.
//
// Tracking the signs of the event functions is necessary in order to implement event detection across steps (see
// taylor_adaptive_detect_cross_step_events() for an explanation). In this function, the objective is to compute the
// signs of all event functions at the end of a step, that is, assuming a forward step [0, h) or a backward step (h, 0],
// at t = h (note that h here is the integration timestep *after* possibly being clamped by a terminal event). The
// computation is mathematically exact in all cases, except if the integration step was cut short by a terminal event.
// In such a case, the sign of that event function is forcibly set to zero. This is justified by the fact that the sign
// tracking mechanism is meant to identify missed roots in-between steps, and when the step has been cut short by a
// terminal event, we have by definition identified a root at the step boundary and there's no point in looking for
// missed roots via sign changes which would anyway be indistinguishable from the root just identified. As an added
// bonus, this also guarantees that the result of in-step detection remains consistent with the result of cross-step
// detection.
//
// 'h' is the (signed) timestep size (positive for forward integration, negative for backward integration). 'edd' is the
// ed_data instance for the integrator. 'ev_begin' is the index in edd.m_ev_jet where the Taylor coefficients for the
// event functions begin. 'order' is the order of the Taylor series.
//
// This function will update the m_ev_signs_end_step member in edd with the signs of the Taylor series of the event
// functions at the end of the step. For h == 0, the signs are left unchanged. The function must be called after event
// detection ran on finite inputs, and after h was possibly clamped by a terminal event.
//
// Cross-step sign tracking is enabled only for events whose cross-step flag is enabled. The signs of the other events
// are left untouched (i.e., unknown).
template <typename T>
void taylor_adaptive_update_ev_signs_end_step(const T &h, auto &edd, const auto ev_begin, const auto order)
{
    if (h == 0) {
        // h == 0 means we took a zero step (either because the user or the automatic timestep deduction produced a
        // value of 0, or because a terminal event triggered exactly at the beginning of the timestep). In such case,
        // the signs of the event functions remain unchanged.
        return;
    }

    auto &ev_signs_end_step = edd.m_ev_signs_end_step;
    const auto &ev_fex_check_res = edd.m_ev_fex_check_res;

    // Cache the number of terminal events.
    const auto n_tes = edd.m_tes.size();

    for (decltype(ev_signs_end_step.size()) idx = 0; idx < ev_signs_end_step.size(); ++idx) {
        // Check whether cross-step tracking is enabled for the current event. If it is not, continue to the next event.
        if (taylor_skip_event_cross_step(edd, n_tes, idx)) {
            continue;
        }

        using enum event_sign_end_step;

        // Fetch a span over the Taylor coefficients for the current event.
        const auto cfs_span = std::span<const T>{
            edd.m_ev_jet.data() + ev_begin + idx * (order + 1u),
            boost::numeric_cast<std::size_t>(order + 1u),
        };

        // NOTE: h != 0 here implies that ev_fex_check_res was filled in by detect_events(), so we are sure we are
        // working with up-to-date values.
        if (ev_fex_check_res[idx]) {
            // The happy path: the fast exclusion check passed for the current event, thus the event function has no
            // roots in the (possibly clamped) timestep (endpoint h included). The sign at the end of the step is simply
            // the sign at the beginning of the step, which is given exactly by the constant coefficient of the Taylor
            // polynomial (guaranteed to be nonzero, otherwise the fast exclusion check would have not passed).
            //
            // NOTE: this is a mathematically-certified sign.
            const auto &cf0 = cfs_span[0];
            assert(cf0 != 0);
            ev_signs_end_step[idx] = (cf0 > 0) ? positive : negative;
            continue;
        }

        // NOTE: if a terminal event triggered, it is the first element of edd.m_d_tes and h has been clamped to its
        // trigger time. Terminal events come first in ev_signs_end_step, hence their indices coincide.
        if (!edd.m_d_tes.empty() && idx == std::get<0>(edd.m_d_tes[0])) {
            // The terminal event that ended the step. We consider the event function to be zero at the end of the step.
            // Note that this is not necessarily mathematically correct as the location of the root itself is not
            // certified. Nevertheless, we accept the fuzziness on the root location (like we do elsewhere in the code)
            // and setting zero here keeps things logically consistent with the event detection that just took place.
            //
            // NOTE: setting this to zero will very likely trigger another detection when the integrator resumes in the
            // next step. We are relying on the (nonzero) cooldown mechanism to ignore the second detection.
            ev_signs_end_step[idx] = zero;
            continue;
        }

        // As a last resort, we rigorously evaluate the Taylor series at the end of the step.
        //
        // First, we try with the JITted rigorous poly eval enclosure.
        //
        // Compute the enclosure.
        T enc[] = {num_zero_like(h), num_zero_like(h)};
        edd.m_jit_data->m_eval_enclosure(cfs_span.data(), &h, enc);

        // Check the sign of the enclosure.
        if (enc[0] > 0) {
            ev_signs_end_step[idx] = positive;
            continue;
        }
        if (enc[1] < 0) {
            ev_signs_end_step[idx] = negative;
            continue;
        }

        // Interval arithmetic could not determine the sign: evaluate the Taylor series exactly in rational arithmetic.
        ev_signs_end_step[idx]
            = static_cast<event_sign_end_step>(poly_exact_sign(cfs_span.data(), cfs_span.size() - 1u, h, 1));
    }
}

} // namespace

} // namespace detail

// Implementation detail to make a single integration timestep.
//
// The magnitude of the timestep is automatically deduced, but it will always be not greater than abs(max_delta_t). The
// propagation is done forward in time if max_delta_t >= 0, backwards in time otherwise.
//
// The function will return a tuple containing a flag describing the outcome of the integration, and the integration
// timestep that was used.
//
// NOTE: for the docs:
//
// - outcome:
//   - if non-finite values are detected in the internal state of the integrator, err_nf_state. This happens if the time
//     or the state vector are non-finite at the end of the timestep or, in the presence of events, if any of the inputs
//     of event detection (the timestep, the maximum error on the Taylor series of the event equations and the Taylor
//     coefficients of the event equations) is non-finite. In this case, the state vector, the time and the last
//     timestep are updated nevertheless, and no event callback is invoked; else
//   - if terminal events trigger, the index ev_idx of the first terminal event triggering, encoded as ev_idx if the
//     integration should continue (i.e., the event has a callback which returned true), and as -ev_idx - 1 otherwise;
//     else
//   - either time_limit or success, depending on whether max_delta_t was used as a timestep or not;
// - event detection happens in the [0, h) half-open range (that is, all detected events are guaranteed to trigger
//   within the [0, h) range). Thus, if the timestep ends up being zero (either because max_delta_t == 0 or the inferred
//   timestep is zero), then event detection is skipped altogether;
// - if event detection fails (e.g., the location of a root cannot be determined at the working precision), an
//   exception is thrown and the integrator is left unchanged;
// - the execution of the events' callbacks is guaranteed to proceed in chronological order;
// - a timestep h == 0 will still result in m_last_h being updated (to zero) and the Taylor coefficients being recorded
//   in the internal array (if wtc == true, or always in the presence of events). That is, h == 0 is not treated in any
//   special way.
template <supported_fp_type T>
std::tuple<taylor_outcome, T> taylor_adaptive<T>::step_impl(const T max_delta_t, const bool wtc)
{
    using std::abs;
    using std::isfinite;

#if !defined(NDEBUG)
    // NOTE: this is the only precondition on max_delta_t.
    using std::isnan;
    assert(!isnan(max_delta_t));
#endif

    assert(m_i_data);
    assert(m_i_data->m_busy);

    if constexpr (std::is_same_v<T, mppp::real>) {
        assert(max_delta_t.get_prec() == this->get_prec());

        // Run the data precision checks.
        this->data_prec_check();
    }

    // Small helper to reduce typing below.
    constexpr auto is_finite = [](const auto &x) { return isfinite(x); };

    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_ta_jit_data);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_state);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_pars);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_time);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_tc);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_last_h);
    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_tol);
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_dim);
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_order);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_cm_tape);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_ed_data);

    auto &m_step_f = m_ta_jit_data->m_step_f;
    auto &m_d_out_f = m_ta_jit_data->m_d_out_f;

    auto h = max_delta_t;

    if (m_step_f.index() == 0u || m_step_f.index() == 2u) {
        assert(!m_ed_data);

        // Invoke the vanilla stepper.
        if (m_step_f.index() == 0u) {
            std::get<0>(m_step_f)(m_state.data(), m_pars.data(), &m_time.hi, &h, wtc ? m_tc.data() : nullptr);
        } else {
            assert(m_cm_tape.size() == m_i_data->m_tape_sa[0]);
            assert(m_cm_tape.get_allocator().get_alignment() == m_i_data->m_tape_sa[1]);

            std::get<2>(m_step_f)(m_state.data(), m_pars.data(), &m_time.hi, &h, wtc ? m_tc.data() : nullptr,
                                  m_cm_tape.data());
        }

        // Update the time.
        m_time += h;

        // Store the last timestep.
        m_last_h = h;

        // Check if the time or the state vector are non-finite at the end of the timestep.
        if (!is_finite(m_time) || !std::ranges::all_of(m_state, is_finite)) [[unlikely]] {
            return std::tuple{taylor_outcome::err_nf_state, std::move(h)};
        }

        return std::tuple{h == max_delta_t ? taylor_outcome::time_limit : taylor_outcome::success, std::move(h)};
    } else {
        assert(m_ed_data);

        auto &edd = *m_ed_data;

        // NOTE: the integration direction is inferred from max_delta_t.
        const auto forward = (max_delta_t >= 0);

        // Invoke the stepper for event handling. We will record the norm infinity of the state vector + event equations
        // at the beginning of the timestep for later use.
        auto max_abs_state = detail::num_zero_like(h);
        if (m_step_f.index() == 1u) {
            std::get<1>(m_step_f)(edd.m_ev_jet.data(), m_state.data(), m_pars.data(), &m_time.hi, &h, &max_abs_state);
        } else {
            assert(m_cm_tape.size() == m_i_data->m_tape_sa[0]);
            assert(m_cm_tape.get_allocator().get_alignment() == m_i_data->m_tape_sa[1]);

            std::get<3>(m_step_f)(edd.m_ev_jet.data(), m_state.data(), m_pars.data(), &m_time.hi, &h, &max_abs_state,
                                  m_cm_tape.data());
        }

        // Compute the maximum absolute error on the Taylor series of the event equations, which we will use for
        // automatic cooldown deduction. If max_abs_state is not finite, set g_eps to infinity so that event detection
        // will be skipped and we exit early with err_nf_state.
        //
        // NOTE: a +inf g_eps can also be generated via overflow in the calculation. In that case, event detection will
        // also be skipped and we exit early with err_nf_state.
        const auto g_eps = [&] {
            if (is_finite(max_abs_state)) {
                // Are we in absolute or relative error control mode?
                const auto abs_or_rel = max_abs_state <= 1;

                // Estimate the size of the largest remainder in the Taylor series of both the dynamical equations and
                // the events.
                //
                // NOTE: clang-tidy suggests constness but this prevents moving out (important for mppp::real).
                //
                // NOLINTNEXTLINE(misc-const-correctness)
                auto max_r_size = abs_or_rel ? m_tol : (m_tol * max_abs_state);

                // NOTE: depending on m_tol, max_r_size is arbitrarily small, but the real integration error cannot be
                // too small due to floating-point truncation. This is the case for instance if we use sub-epsilon
                // integration tolerances to achieve Brouwer's law. In such a case, we cap the value of g_eps, using eps
                // * max_abs_state as an estimation of the smallest number that can be resolved with the current
                // floating-point type.
                //
                // NOTE: clang-tidy suggests constness but this prevents moving out (important for mppp::real).
                //
                // NOLINTNEXTLINE(misc-const-correctness)
                auto tmp = detail::num_eps_like(max_abs_state) * max_abs_state;

                // NOTE: the if condition in the next line is equivalent, in relative error control mode, to:
                //
                // if (m_tol < eps)
                if (max_r_size < tmp) {
                    return tmp;
                } else {
                    return max_r_size;
                }
            } else {
                return detail::num_inf_like(max_abs_state);
            }
        }();

        if constexpr (std::is_same_v<T, mppp::real>) {
            assert(g_eps.get_prec() == this->get_prec());
        }

        // Flag to signal that all the input data for event detection is finite.
        //
        // NOTE: event detection requires a finite h, a finite g_eps and finite Taylor coefficients for the event
        // functions.
        //
        // NOTE: ev_begin is the index in edd.m_ev_jet where the Taylor coefficients for the event functions begin. It
        // is computed in at least 32-bit unsigned arithmetic. edd.m_ev_jet's size is guaranteed to fit in 32-bit
        // unsigned ints, hence no overflow/wraparound is possible.
        const auto ev_begin = m_dim * (m_order + 1u);
        const auto ed_finite = is_finite(h) && is_finite(g_eps)
                               && std::ranges::all_of(edd.m_ev_jet.data() + ev_begin,
                                                      edd.m_ev_jet.data() + edd.m_ev_jet.size(), is_finite);

        // NOTE: run event detection only if all its input data is finite.
        if (ed_finite) [[likely]] {
            // Do the in-step event detection.
            edd.detect_events(h, m_order, m_dim);

            // Do the cross-step event detection.
            detail::taylor_adaptive_detect_cross_step_events(forward, h, edd, ev_begin, m_order);

            // NOTE: before this point, we did not alter any user-visible data in the integrator (just temporary
            // memory). From here until we start invoking the callbacks, everything is noexcept, so we don't risk
            // leaving the integrator in a half-baked state.

            // We now have to post-process the list of detected events, which are unordered and may contain duplicates.
            // For terminal events, we are interested only in the first event triggering in chronological order. It will
            // be placed at the first position of edd.m_d_tes. Duplicates need not be removed here, as only the first
            // event is used.
            //
            // NOTE: in case of separate events triggering at exactly the same time, the implementation of taylor_ev_cmp
            // guarantees that the event with the lowest index takes precedence.
            if (!edd.m_d_tes.empty()) {
                const auto earliest_it = std::ranges::min_element(edd.m_d_tes, detail::taylor_ev_cmp);
                std::ranges::iter_swap(earliest_it, edd.m_d_tes.begin());
            }

            // For non-terminal events, we want to sort the detected events and remove duplicates.
            if (!edd.m_d_ntes.empty()) {
                // NOTE: the sort is deterministic, since equivalent tuples are identical (the comparator uses abs(t),
                // but the nonzero times all have the same sign, and the zero times are all +0).
                std::ranges::sort(edd.m_d_ntes, detail::taylor_ev_cmp);

                // Remove duplicates.
                edd.m_d_ntes.erase(std::unique(edd.m_d_ntes.begin(), edd.m_d_ntes.end(), detail::taylor_ev_eq),
                                   edd.m_d_ntes.end());
            }

            // If we have terminal events we need to update the value of h.
            if (!edd.m_d_tes.empty()) {
                if constexpr (std::is_same_v<T, mppp::real>) {
                    // NOTE: event detection is expected to preserve the working precision for mppp::real. Assert it.
                    assert(std::get<1>(edd.m_d_tes[0]).get_prec() == this->get_prec());
                }
                h = std::get<1>(edd.m_d_tes[0]);
            }
        }

        // Write unconditionally the tcs for the state.
        std::ranges::copy(edd.m_ev_jet.data(), edd.m_ev_jet.data() + ev_begin, m_tc.data());

        // Update the state.
        m_d_out_f(m_state.data(), edd.m_ev_jet.data(), &h);

        // Update the time.
        m_time += h;

        // Store the last timestep.
        m_last_h = h;

        // Exit early if time or the state vector are non-finite at the end of the timestep, or if event detection could
        // not be performed due to non-finite inputs.
        if (!ed_finite || !is_finite(m_time) || !std::ranges::all_of(m_state, is_finite)) [[unlikely]] {
            // NOTE: in case of non-finite data, we want to reset m_ev_signs_end_step to unknown - we cannot claim
            // anything about the signs of the event functions.
            std::ranges::fill(edd.m_ev_signs_end_step, detail::event_sign_end_step::unknown);
            return std::tuple{taylor_outcome::err_nf_state, std::move(h)};
        }

        // Update the cooldowns.
        for (auto &cd : edd.m_te_cooldowns) {
            if (cd) {
                // Check if the timestep we just took brought this event outside the cooldown.
                const auto tmp = cd->first + h;

                if (abs(tmp) >= cd->second) {
                    // We are now outside the cooldown period for this event, reset cd.
                    cd.reset();
                } else {
                    // Still in cooldown, update the time spent in cooldown.
                    cd->first = tmp;
                }
            }
        }

        // Update the signs of the event functions at the end of the step.
        detail::taylor_adaptive_update_ev_signs_end_step(h, edd, ev_begin, m_order);

        // If we don't have terminal events, we will invoke the callbacks of *all* the non-terminal events. Otherwise,
        // we need to figure out which non-terminal events do not happen because their time coordinate is at or after
        // the first terminal event.
        const auto ntes_end_it
            = edd.m_d_tes.empty()
                  ? edd.m_d_ntes.end()
                  : std::lower_bound(edd.m_d_ntes.begin(), edd.m_d_ntes.end(), h, [](const auto &ev, const auto &t) {
                        return detail::cmp_abs(std::get<1>(ev), t) < 0;
                    });

        // Invoke the callbacks of the non-terminal events guaranteed to happen before the first terminal event.
        for (auto it = edd.m_d_ntes.begin(); it != ntes_end_it; ++it) {
            const auto &t = *it;
            auto &cb = edd.m_ntes[std::get<0>(t)].get_callback();
            assert(cb);

            // Compute the time coordinate to pass to the callback.
            //
            // NOLINTNEXTLINE(misc-const-correctness)
            auto cb_tm = static_cast<T>(m_time - m_last_h + std::get<1>(t));

            if constexpr (std::same_as<T, mppp::real>) {
                // NOTE: for mppp::real the event detection machinery is expected to keep the correct working precision.
                assert(cb_tm.get_prec() == this->get_prec());
            }

            cb(*this, std::move(cb_tm), std::get<2>(t));
        }

        // The return value of the first terminal event's callback. It will be unused if there are no terminal events.
        bool te_cb_ret = false;

        if (!edd.m_d_tes.empty()) {
            // Fetch the first terminal event.
            const auto te_idx = std::get<0>(edd.m_d_tes[0]);
            assert(te_idx < edd.m_tes.size());
            auto &te = edd.m_tes[te_idx];

            // Set the corresponding cooldown.
            if (const auto &cd = te.get_cooldown()) {
                // Cooldown explicitly provided by the user, use it.
                edd.m_te_cooldowns[te_idx].emplace(0, *cd);
            } else {
                // Deduce the cooldown automatically.
                //
                // NOTE: if g_eps is not finite, we never end up here. The derivative of the event equation must also be
                // finite, otherwise event detection would have thrown.
                edd.m_te_cooldowns[te_idx].emplace(0,
                                                   detail::taylor_deduce_cooldown(g_eps, std::get<3>(edd.m_d_tes[0])));
            }

            // Invoke the callback of the first terminal event, if it has one.
            if (auto &te_cb = te.get_callback()) {
                te_cb_ret = te_cb(*this, std::get<2>(edd.m_d_tes[0]));
            }
        }

        if (edd.m_d_tes.empty()) {
            // No terminal events detected, return success or time limit.
            return std::tuple{h == max_delta_t ? taylor_outcome::time_limit : taylor_outcome::success, std::move(h)};
        } else {
            // Terminal event detected. Fetch its index.
            const auto ev_idx = static_cast<std::int64_t>(std::get<0>(edd.m_d_tes[0]));

            // NOTE: if te_cb_ret is true, it means that the terminal event has a callback and its invocation returned
            // true (meaning that the integration should continue). Otherwise, either the terminal event has no callback
            // or its callback returned false, meaning that the integration must stop.
            //
            // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
            return std::tuple{taylor_outcome{te_cb_ret ? ev_idx : (-ev_idx - 1)}, std::move(h)};
        }
    }
}

template <supported_fp_type T>
std::tuple<taylor_outcome, T> taylor_adaptive<T>::step(const bool wtc)
{
    const auto bg = make_busy_guard("step");

    // NOTE: time limit +inf means integration forward in time
    // and no time limit.
    if constexpr (std::is_same_v<T, mppp::real>) {
        return step_impl(mppp::real{mppp::real_kind::inf, this->get_prec()}, wtc);
    } else {
        return step_impl(std::numeric_limits<T>::infinity(), wtc);
    }
}

template <supported_fp_type T>
std::tuple<taylor_outcome, T> taylor_adaptive<T>::step_backward(const bool wtc)
{
    const auto bg = make_busy_guard("step_backward");

    if constexpr (std::is_same_v<T, mppp::real>) {
        return step_impl(mppp::real{mppp::real_kind::inf, -1, this->get_prec()}, wtc);
    } else {
        return step_impl(-std::numeric_limits<T>::infinity(), wtc);
    }
}

template <supported_fp_type T>
std::tuple<taylor_outcome, T> taylor_adaptive<T>::step(T max_delta_t, const bool wtc)
{
    using std::isnan;

    const auto bg = make_busy_guard("step");

    if (isnan(max_delta_t)) {
        throw std::invalid_argument(
            "A NaN max_delta_t was passed to the step() function of an adaptive Taylor integrator");
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        max_delta_t.prec_round(this->get_prec());
    }

    return step_impl(std::move(max_delta_t), wtc);
}

// Reset all cooldowns for the terminal events.
template <supported_fp_type T>
void taylor_adaptive<T>::reset_cooldowns() noexcept
{
    if (m_i_data->m_ed_data) {
        for (auto &cd : m_i_data->m_ed_data->m_te_cooldowns) {
            cd.reset();
        }
    }
}

// Reset the sign tracking for the event functions.
template <supported_fp_type T>
void taylor_adaptive<T>::reset_event_signs() noexcept
{
    if (m_i_data->m_ed_data) {
        std::ranges::fill(m_i_data->m_ed_data->m_ev_signs_end_step, detail::event_sign_end_step::unknown);
    }
}

// NOTE: possible outcomes:
//
// - err_nf_state if a non-finite state was generated, else
// - cb_stop if the propagation was interrupted via callback, else
// - an event index if a stopping terminal event was encountered, else
// - time_limit if the propagation was performed up to the final time, else
// - step_limit if the max_steps limit was reached.
//
// The callback is always executed at the end of each timestep, unless a non-finite state was detected. The continuous
// output is always updated at the end of each timestep, unless a non-finite state was detected.
template <supported_fp_type T>
std::tuple<taylor_outcome, T, T, std::size_t, std::optional<continuous_output<T>>, step_callback<T>>
taylor_adaptive<T>::propagate_until_impl(detail::dfloat<T> t, const std::size_t max_steps, T max_delta_t,
                                         step_callback<T> cb, const bool wtc_, const bool with_c_out)
{
    using std::abs;
    using std::isfinite;
    using std::isnan;

    assert(m_i_data->m_busy);

    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_time);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_tc);
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_dim);
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_order);
    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_tplt_state);
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_high_accuracy);

    // Check the current time.
    if (!isfinite(m_time)) [[unlikely]] {
        throw std::invalid_argument("Cannot invoke the propagate_until() function of an adaptive Taylor integrator if "
                                    "the current time is not finite");
    }

    // Check the final time.
    if (!isfinite(t)) [[unlikely]] {
        throw std::invalid_argument(
            "A non-finite time was passed to the propagate_until() function of an adaptive Taylor integrator");
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        assert(t.hi.get_prec() == t.lo.get_prec());
        t.hi.prec_round(this->get_prec());
        t.lo.prec_round(this->get_prec());

        max_delta_t.prec_round(this->get_prec());
    }

    // Check max_delta_t.
    if (isnan(max_delta_t)) [[unlikely]] {
        throw std::invalid_argument(
            "A nan max_delta_t was passed to the propagate_until() function of an adaptive Taylor integrator");
    }
    if (max_delta_t <= 0) [[unlikely]] {
        throw std::invalid_argument(
            "A non-positive max_delta_t was passed to the propagate_until() function of an adaptive Taylor integrator");
    }

    // If with_c_out is true, we always need to write the Taylor coefficients.
    const auto wtc = wtc_ || with_c_out;

    // These vectors are used in the construction of the continuous output. If continuous output is not requested, they
    // will remain empty.
    std::vector<T> c_out_tcs, c_out_times_hi, c_out_times_lo;
    if (with_c_out) {
        // Push in the starting time.
        c_out_times_hi.push_back(m_time.hi);
        c_out_times_lo.push_back(m_time.lo);
    }

    // Initial values for the step counter and the min/max abs of the integration timesteps.
    boost::safe_numerics::safe<std::size_t> step_counter = 0;
    // NOTE: in case of mppp::real, we know that max_delta_t has the correct precision by now.
    T min_h = detail::num_inf_like(max_delta_t), max_h = detail::num_zero_like(max_delta_t);

    // Init the remaining time.
    //
    // NOTE: for mppp::real, manipulations on rem_time involve only t and m_time: t has been rounded to the integrator
    // precision, and m_time is modified only by step_impl() and by the snap to t below (both of which preserve the
    // precision). Thus, rem_time will always keep the correct precision.
    //
    // NOTE: for mppp::real, due to the lack of gradual underflow in MPFR, rem_time could come out zero even if t !=
    // m_time (this requires numbers absurdly small in magnitude). This will result in a single zero step followed by
    // the time snapping to t.
    auto rem_time = t - m_time;

    // Check it.
    if (!isfinite(rem_time)) [[unlikely]] {
        throw std::invalid_argument("The final time passed to the propagate_until() function of an adaptive Taylor "
                                    "integrator results in an overflow condition");
    }

    // Helper to compute the sign of rem_time: -1, 0 or 1.
    const auto sgn_rem_time = [&rem_time, dl_zero = detail::dfloat<T>(detail::num_zero_like(max_delta_t))] {
        return static_cast<int>(dl_zero < rem_time) - static_cast<int>(dl_zero > rem_time);
    };

    // Cache the integration direction: this is the initial sign of rem_time.
    const auto t_dir = sgn_rem_time();

    // Helper to create the continuous output object.
    const auto make_c_out = [&] -> std::optional<continuous_output<T>> {
        if (with_c_out) {
            if (c_out_times_hi.size() < 2u) {
                // NOTE: this means that the first step resulted in a non-finite state.
                return {};
            }

            // Construct the return value.
            continuous_output<T> ret(m_tplt_state.make_similar());

            // Fill in the data.
            ret.m_tcs = std::move(c_out_tcs);
            ret.m_times_hi = std::move(c_out_times_hi);
            ret.m_times_lo = std::move(c_out_times_lo);

            // Prepare the output vector.
            //
            // NOTE: in case of mppp::real, we know that max_delta_t has the correct precision by now.
            ret.m_output.resize(boost::numeric_cast<decltype(ret.m_output.size())>(m_dim),
                                detail::num_zero_like(max_delta_t));

            // Add the continuous output function.
            ret.add_c_out_function(m_order, m_dim, m_high_accuracy);

            return std::optional{std::move(ret)};
        } else {
            return {};
        }
    };

    // Helper to update the continuous output data after a timestep.
    const auto update_c_out = [&] {
        if (with_c_out) {
#if !defined(NDEBUG)
            const detail::dfloat<T> prev_time(c_out_times_hi.back(), c_out_times_lo.back());
#endif

            c_out_times_hi.push_back(m_time.hi);
            c_out_times_lo.push_back(m_time.lo);

#if !defined(NDEBUG)
            const detail::dfloat<T> new_time(c_out_times_hi.back(), c_out_times_lo.back());
            assert(isfinite(new_time));
            // NOTE: these assertions are written in this non-strict form because there are cases in which consecutive
            // equal times may occur.
            if (t_dir == 1) {
                assert(!(new_time < prev_time));
            } else if (t_dir == -1) {
                assert(!(new_time > prev_time));
            }
#endif

            c_out_tcs.insert(c_out_tcs.end(), m_tc.begin(), m_tc.end());
        }
    };

    // Cache the presence/absence of a callback.
    const auto with_cb = static_cast<bool>(cb);

    // Run the callback's pre_hook() function, if needed.
    if (with_cb) {
        cb.pre_hook(*this);
    }

    // Small helper to construct the return value.
    //
    // NOTE: this will consume min_h, max_h, cb and, via make_c_out, the continuous output data.
    const auto make_retval = [&min_h, &max_h, &cb, &step_counter, &make_c_out](const taylor_outcome oc) {
        return std::tuple{
            oc, std::move(min_h), std::move(max_h), static_cast<std::size_t>(step_counter), make_c_out(), std::move(cb),
        };
    };

    while (true) {
        // NOTE: rem_time is guaranteed to be finite: we check it explicitly both on creation and every time it is
        // updated. We also make sure to exit the loop if its sign changes, so that this assertion can never fire.
        assert(sgn_rem_time() == t_dir);

        // Compute the max integration times for this timestep.
        //
        // NOTE: clang-tidy suggests constness but this prevents moving (important for mppp::real).
        //
        // NOLINTNEXTLINE(misc-const-correctness)
        auto dt_limit = (t_dir >= 0) ? std::min(detail::dfloat<T>(max_delta_t), rem_time)
                                     : std::max(detail::dfloat<T>(-max_delta_t), rem_time);
        // NOTE: if dt_limit is zero, step_impl() will always return time_limit.
        const auto [oc, h] = step_impl(std::move(dt_limit.hi), wtc);

        if (oc == taylor_outcome::err_nf_state) [[unlikely]] {
            // If a non-finite state is detected, we do *not* want to execute the propagate() callback and we do *not*
            // want to update the continuous output. Just exit.
            return make_retval(oc);
        }

        // Update the number of steps.
        ++step_counter;

        // Update min_h/max_h, but only if the outcome is success (otherwise the step was artificially clamped either by
        // a time limit or by a terminal event).
        if (oc == taylor_outcome::success) {
            const auto abs_h = abs(h);
            min_h = std::min(min_h, abs_h);
            max_h = std::max(max_h, abs_h);
        }

        // Establish whether we hit the time limit and/or a stopping terminal event.
        //
        // NOTE: we check h == rem_time.hi, instead of just oc == time_limit, because clamping via max_delta_t could
        // also result in time_limit.
        const auto time_limit_reached = (h == rem_time.hi);
        const bool ste_detected = (oc > taylor_outcome::success) && (oc < taylor_outcome{0});

        // Update the remaining time.
        rem_time = t - m_time;

        // Check finiteness.
        //
        // NOTE: this is likely impossible to trigger, but the check is cheap.
        if (!isfinite(rem_time)) [[unlikely]] {
            return make_retval(taylor_outcome::err_nf_state); // LCOV_EXCL_LINE
        }

        // Detect if rem_time changed sign. This happens if t_dir is not zero and either we landed exactly on t or we
        // overshot t due to floating-point rounding.
        //
        // NOTE: a sign change will be regarded equivalent to reaching the time limit.
        const auto rem_time_sign_flip = (sgn_rem_time() != t_dir);

        // If we hit the time limit, or if rem_time changed sign, snap the time coordinate to t before updating the
        // continuous output and returning.
        //
        // NOTE: due to rounding, reaching the time limit does not necessarily mean that m_time is exactly t, since, in
        // floating-point arithmetic, a + (b - a) may differ from b. By snapping, we are technically committing an
        // error, since the single step we took did not bring us exactly to t, but rather to a very small distance from
        // it. This difference will be at the level of the floating-point epsilon, thus we accept it with the goal of
        // providing a more polished UX (i.e., if a user asks for a propagation up to t, the final time is guaranteed to
        // be t exactly).
        //
        // NOTE: the snapping won't take place if an exception is thrown between the step_impl() call and here, or if
        // the assignment below throws. This is ok, since an exception signals failure in any case.
        if (time_limit_reached || rem_time_sign_flip) {
            m_time = t;
        }

        // Update the continuous output data.
        update_c_out();

        // Execute the propagate() callback, if applicable.
        if (with_cb) {
            // Execute the cb.
            const auto ret_cb = cb(*this);

            if (!ret_cb) {
                // Interruption via callback.
                return make_retval(taylor_outcome::cb_stop);
            }
        }

        // After having invoked the propagate() callback, we can now break out if necessary.

        // Stopping terminal event.
        if (ste_detected) {
            return make_retval(oc);
        }

        // Time limit or rem_time sign flip.
        if (time_limit_reached || rem_time_sign_flip) {
            assert(!time_limit_reached || oc == taylor_outcome::time_limit);
            return make_retval(taylor_outcome::time_limit);
        }

        // Step limit reached.
        //
        // NOTE: if max_steps is 0 (i.e., no limit on the number of steps), then this condition will never trigger as,
        // by this point, we are sure step_counter is at least 1.
        if (step_counter == max_steps) {
            return make_retval(taylor_outcome::step_limit);
        }
    }
}

template <supported_fp_type T>
std::tuple<taylor_outcome, T, T, std::size_t, std::optional<continuous_output<T>>, step_callback<T>>
taylor_adaptive<T>::propagate_for_impl(T delta_t, std::size_t max_steps, T max_delta_t, step_callback<T> cb, bool wtc,
                                       bool with_c_out)
{
    assert(m_i_data->m_busy);

    return propagate_until_impl(m_i_data->m_time + std::move(delta_t), max_steps, std::move(max_delta_t), std::move(cb),
                                wtc, with_c_out);
}

// NOTE: possible outcomes:
//
// - the outcome of the initial propagation up to grid[0] (err_nf_state, step_limit or the index of a stopping terminal
//   event), if it is not time_limit, else
// - err_nf_state if a non-finite state was generated, else
// - cb_stop if the propagation was interrupted via callback, else
// - an event index if a stopping terminal event was encountered, else
// - time_limit if the propagation was performed up to the last grid point, else
// - step_limit if the max_steps limit was reached.
//
// In case of interruption via callback, stopping terminal event or step limit, the grid points falling within the last
// timestep are processed before returning. The returned vector contains the state only for the grid points that were
// processed.
//
// The callback is executed at the end of each timestep taken after the initial propagation up to grid[0], unless a
// non-finite state was detected.
template <supported_fp_type T>
std::tuple<taylor_outcome, T, T, std::size_t, step_callback<T>, std::vector<T>>
taylor_adaptive<T>::propagate_grid_impl(std::vector<T> grid, std::size_t max_steps, T max_delta_t, step_callback<T> cb)
{
    using std::abs;
    using std::isfinite;
    using std::isnan;

    assert(m_i_data->m_busy);

    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_time);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_state);
    HEYOKA_TAYLOR_REF_FROM_I_DATA(m_d_out);

    if (!isfinite(m_time)) [[unlikely]] {
        throw std::invalid_argument(
            "Cannot invoke propagate_grid() in an adaptive Taylor integrator if the current time is not finite");
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        max_delta_t.prec_round(this->get_prec());
    }

    // Check max_delta_t.
    if (isnan(max_delta_t)) [[unlikely]] {
        throw std::invalid_argument(
            "A nan max_delta_t was passed to the propagate_grid() function of an adaptive Taylor integrator");
    }
    if (max_delta_t <= 0) [[unlikely]] {
        throw std::invalid_argument(
            "A non-positive max_delta_t was passed to the propagate_grid() function of an adaptive Taylor integrator");
    }

    // Check the grid.
    if (grid.empty()) [[unlikely]] {
        throw std::invalid_argument(
            "Cannot invoke propagate_grid() in an adaptive Taylor integrator if the time grid is empty");
    }

    constexpr auto nf_err_msg
        = "A non-finite time value was passed to propagate_grid() in an adaptive Taylor integrator";
    constexpr auto ig_err_msg_tplt
        = "An invalid time grid was passed to propagate_grid() in an adaptive Taylor integrator: {}";

    // Check the first point.
    if (!isfinite(grid[0])) [[unlikely]] {
        throw std::invalid_argument(nf_err_msg);
    }

    // Ensure all grid points have the correct precision for real.
    if constexpr (std::is_same_v<T, mppp::real>) {
        for (auto &val : grid) {
            val.prec_round(this->get_prec());
        }
    }

    if (grid.size() > 1u) {
        // Helper to infer the grid direction from the grid values at indices i and i-1. The helper will also check that
        // grid[i] is finite and that grid[i] - grid[i-1] is not zero.
        const auto infer_grid_direction = [&](const auto i) {
            assert(i > 0u);
            assert(i < grid.size());

            // Finiteness check.
            if (!isfinite(grid[i])) [[unlikely]] {
                throw std::invalid_argument(nf_err_msg);
            }

            // Compute the direction from the sign of the difference between grid[i] and grid[i-1].
            const auto diff = grid[i] - grid[i - 1u];
            const auto dir = static_cast<int>(0 < diff) - static_cast<int>(diff < 0);

            // NOTE: dir == 0 for IEEE floating-point numbers can occur only if grid[i] == grid[i-1], thanks to gradual
            // underflow. For mppp::real, in corner cases it can happen that dir == 0 even if grid[i] != grid[i-1]. This
            // happens because MPFR by default does not implement subnormal numbers.
            if (dir == 0) [[unlikely]] {
                throw std::invalid_argument(
                    fmt::format(ig_err_msg_tplt, "two consecutive grid values are too close to each other"));
            }

            return dir;
        };

        // Infer the grid direction using elements at indices 0 and 1.
        const auto grid_dir = infer_grid_direction(1u);

        // Check the remaining points.
        for (decltype(grid.size()) i = 2; i < grid.size(); ++i) {
            if (infer_grid_direction(i) != grid_dir) [[unlikely]] {
                throw std::invalid_argument(fmt::format(ig_err_msg_tplt, "the grid is not monotonic"));
            }
        }
    }

    // Require that the user provides a grid starting from the current integrator time, modulo the double-length
    // correction.
    if (m_time.hi != grid[0]) [[unlikely]] {
        throw std::invalid_argument(
            fmt::format("When invoking propagate_grid(), the first element of the time grid "
                        "must match the current time coordinate - however, the first element of the time grid has a "
                        "value of {}, while the current time coordinate is {}",
                        grid[0], m_time.hi));
    }

    // Pre-allocate the return value.
    std::vector<T> retval;
    retval.reserve(boost::safe_numerics::safe<decltype(retval.size())>(grid.size()) * get_dim());

    // Initial values for the counter and the min/max abs of the integration timesteps.
    boost::safe_numerics::safe<std::size_t> step_counter = 0;
    // NOTE: in case of mppp::real, we know that max_delta_t has the correct precision by now.
    T min_h = detail::num_inf_like(max_delta_t), max_h = detail::num_zero_like(max_delta_t);

    // Small helper to construct the return value.
    //
    // NOTE: this will consume min_h, max_h, cb and retval.
    const auto make_retval = [&min_h, &max_h, &step_counter, &cb, &retval](const taylor_outcome oc) {
        return std::tuple{
            oc,
            std::move(min_h),
            std::move(max_h),
            static_cast<std::size_t>(step_counter),
            std::move(cb),
            std::move(retval),
        };
    };

    // Propagate the system up to the first grid point.
    //
    // This is necessary because the user cannot pass as starting point in the grid a time coordinate which is *exactly*
    // equal to m_time, due to the usage of a double-length representation. Thus, we take a small step to ensure that we
    // will be starting with the time coordinate *exactly* at grid[0].
    //
    // NOTE: if the integrator time is already exactly at grid[0], then propagate_until() will take a zero timestep,
    // resulting in no event detection being performed.
    //
    // NOTE: use the same max_steps for the initial propagation, and don't pass the callback.
    //
    // NOTE: we use propagate_until_impl() here, rather than propagate_until(), because the public propagate_grid()
    // function has already set the busy flag, and the busy check in propagate_until() would thus fail.
    const auto oc_until
        = std::get<0>(propagate_until_impl(detail::dfloat<T>(grid[0]), max_steps, max_delta_t, {}, false, false));

    if (oc_until != taylor_outcome::time_limit) [[unlikely]] {
        // The outcome is not time_limit, exit now.
        return make_retval(oc_until);
    }

    // Add the first result (i.e., the state at t=grid[0]) to retval.
    //
    // NOTE: in principle here we could have a state with incorrect precision being added to retval - this happens in
    // case an event callback changes the state precision at the last step of the propagate_until(). This won't have ill
    // effects on the propagate_grid() logic as retval is only written to (we don't use its values in the function
    // logic).
    retval.insert(retval.end(), m_state.begin(), m_state.end());

    // Cache a double-length zero for several uses later.
    const auto dl_zero = detail::dfloat<T>(detail::num_zero_like(max_delta_t));

    // Init the remaining time.
    //
    // NOTE: m_time is guaranteed to have the correct precision, grid was rounded to the integrator precision above -
    // thus rem_time will have the correct precision.
    auto rem_time = grid.back() - m_time;

    // Check it.
    if (!isfinite(rem_time)) [[unlikely]] {
        throw std::invalid_argument("The final time passed to the propagate_grid() function of an adaptive Taylor "
                                    "integrator results in an overflow condition");
    }

    // Helper to compute the sign of rem_time: -1, 0 or 1.
    const auto sgn_rem_time
        = [&rem_time, &dl_zero] { return static_cast<int>(dl_zero < rem_time) - static_cast<int>(dl_zero > rem_time); };

    // Cache the integration direction.
    const auto t_dir = sgn_rem_time();
    assert((t_dir == 0) == (grid.size() == 1u));

    // This flag, if set to something else than success, is used to signal the early interruption of the integration.
    auto interrupt = taylor_outcome::success;

    // Cache the presence/absence of a callback.
    const auto with_cb = static_cast<bool>(cb);

    // Run the callback's pre_hook() function, if needed.
    if (with_cb) {
        cb.pre_hook(*this);
    }

    // Iterate over the remaining grid points.
    for (decltype(grid.size()) cur_grid_idx = 1; cur_grid_idx < grid.size();) {
        // Compute the state of the system via dense output for as many grid points as possible.
        while (true) {
            // Fetch the current time target from the grid.
            const auto &cur_tt = grid[cur_grid_idx];

            // Check whether cur_tt falls within the most recent step, so that we can use dense output.
            //
            // Integrator steps cover time intervals back-to-back in the direction of integration, and the grid points
            // are also ordered in the integration direction. As a consequence, a grid point "belongs" to the first
            // integration step that includes it, and this can be checked by comparing cur_tt with m_time. Once a grid
            // point has been processed, we can move to the next one, which may or may not require taking another step.
            //
            // As usual, we regard the integration steps as half-open intervals.
            //
            // NOTE: on the first iteration of the outer loop (m_time == grid[0]), can_use_d_output is guaranteed to be
            // false, since, for forward integrations, grid[1] > grid[0] == m_time (and conversely for backward
            // integrations). Hence, we will immediately break out, and take as many steps as necessary until cur_tt
            // falls within the most recent step.
            assert(t_dir != 0);
            const auto can_use_d_output = (t_dir > 0) ? (cur_tt < m_time) : (cur_tt > m_time);

            // NOTE: rem_time is zero only after the step reaching grid.back(), where m_time is snapped to grid.back().
            // grid.back() is thus excluded by the half-open check above, hence we force the processing of all remaining
            // grid points in this case.
            if (can_use_d_output || (rem_time == dl_zero)) {
                // The current time target falls within the range of the most recent step. Compute the dense output in
                // cur_tt.
                update_d_output(cur_tt);

                // Add the result to retval.
                retval.insert(retval.end(), m_d_out.begin(), m_d_out.end());
            } else {
                // Cannot use dense output on the current time target, need to take another step.
                break;
            }

            // Move to the next time target, or break out if we have no more.
            if (++cur_grid_idx == grid.size()) {
                break;
            }
        }

        if (cur_grid_idx == grid.size() || interrupt != taylor_outcome::success) {
            // Either we ran out of grid points, or the last step() invocation resulted in early termination.
            break;
        }

        // NOTE: rem_time is guaranteed to be finite: we check it explicitly both on creation and every time it is
        // updated. We also make sure to exit the loop if its sign changes, so that this assertion can never fire.
        assert(sgn_rem_time() == t_dir);

        // Take the next step, making sure to write the Taylor coefficients and to cap the timestep size so that we
        // don't go past the last grid point and we don't use a timestep exceeding max_delta_t.
        //
        // NOTE: clang-tidy suggests constness but this prevents moving (important for mppp::real).
        //
        // NOLINTNEXTLINE(misc-const-correctness)
        auto dt_limit = (t_dir >= 0) ? std::min(detail::dfloat<T>(max_delta_t), rem_time)
                                     : std::max(detail::dfloat<T>(-max_delta_t), rem_time);
        const auto [oc, h] = step_impl(std::move(dt_limit.hi), true);

        if (oc == taylor_outcome::err_nf_state) [[unlikely]] {
            // If a non-finite state is detected, we do *not* want to execute the propagate() callback and we do *not*
            // want to update the return value. Just exit.
            return make_retval(oc);
        }

        // Update the number of steps.
        ++step_counter;

        // Update min_h/max_h, but only if the outcome is success (otherwise the step was artificially clamped either by
        // a time limit or by a terminal event).
        if (oc == taylor_outcome::success) {
            const auto abs_h = abs(h);
            min_h = std::min(min_h, abs_h);
            max_h = std::max(max_h, abs_h);
        }

        // Establish whether we hit the time limit and/or a stopping terminal event.
        //
        // NOTE: we check h == rem_time.hi, instead of just oc == time_limit, because clamping via max_delta_t could
        // also result in time_limit.
        const auto time_limit_reached = (h == rem_time.hi);
        assert(!time_limit_reached || oc == taylor_outcome::time_limit);
        const bool ste_detected = (oc > taylor_outcome::success) && (oc < taylor_outcome{0});

        // Update the remaining time.
        rem_time = grid.back() - m_time;

        // Check finiteness.
        //
        // NOTE: this is likely impossible to trigger, but the check is cheap.
        if (!isfinite(rem_time)) [[unlikely]] {
            return make_retval(taylor_outcome::err_nf_state); // LCOV_EXCL_LINE
        }

        // Detect if rem_time changed sign. This happens if we landed exactly on grid.back() or we overshot grid.back()
        // due to floating-point rounding.
        //
        // NOTE: a sign change will be regarded equivalent to reaching the time limit.
        const auto rem_time_sign_flip = (sgn_rem_time() != t_dir);

        // If we hit the time limit, or if rem_time changed sign, snap the time coordinate to grid.back() and force
        // rem_time to zero. A zero rem_time will force the processing of all remaining grid points.
        //
        // NOTE: due to rounding, reaching the time limit does not necessarily mean that m_time is exactly grid.back(),
        // since, in floating-point arithmetic, a + (b - a) may differ from b. By snapping, we are technically
        // committing an error, since the single step we took did not bring us exactly to grid.back(), but rather to a
        // very small distance from it. This difference will be at the level of the floating-point epsilon, thus we
        // accept it with the goal of providing a more polished UX (i.e., if a user asks for a propagation up to
        // grid.back(), the final time is guaranteed to be grid.back() exactly).
        //
        // NOTE: the snapping won't take place if an exception is thrown between the step_impl() call and here, or if
        // the assignment below throws. This is ok, since an exception signals failure in any case.
        const auto last_step = time_limit_reached || rem_time_sign_flip;
        if (last_step) {
            m_time = detail::dfloat<T>(grid.back());
            rem_time = dl_zero;
        }

        // Check the interruption conditions.
        //
        // NOTE: only one of them must be set.
        //
        // NOTE: in case of interruption, we don't exit immediately: the grid points falling within the most recent step
        // are processed first, at the beginning of the next loop iteration.
        if (with_cb && !cb(*this)) {
            // Interruption via callback.
            interrupt = taylor_outcome::cb_stop;
        } else if (ste_detected) {
            // Interruption via stopping terminal event.
            interrupt = oc;
        } else if (!last_step && step_counter == max_steps) {
            // Interruption via max step limit *before* the last step.
            interrupt = taylor_outcome::step_limit;
        }
    }

    // Return time_limit or the interrupt condition, if the integration was stopped early.
    return make_retval(interrupt == taylor_outcome::success ? taylor_outcome::time_limit : interrupt);
}

template <supported_fp_type T>
const std::variant<llvm_state, llvm_multi_state> &taylor_adaptive<T>::get_llvm_state() const
{
    return m_i_data->m_ta_jit_data->m_llvm_state;
}

template <supported_fp_type T>
const taylor_dc_t &taylor_adaptive<T>::get_decomposition() const
{
    return m_i_data->m_dc;
}

template <supported_fp_type T>
std::uint32_t taylor_adaptive<T>::get_order() const
{
    return m_i_data->m_order;
}

template <supported_fp_type T>
T taylor_adaptive<T>::get_tol() const
{
    return m_i_data->m_tol;
}

template <supported_fp_type T>
bool taylor_adaptive<T>::get_high_accuracy() const
{
    return m_i_data->m_high_accuracy;
}

template <supported_fp_type T>
bool taylor_adaptive<T>::get_compact_mode() const
{
    return m_i_data->m_compact_mode;
}

template <supported_fp_type T>
std::uint32_t taylor_adaptive<T>::get_dim() const
{
    return m_i_data->m_dim;
}

template <supported_fp_type T>
T taylor_adaptive<T>::get_time() const
{
    return static_cast<T>(m_i_data->m_time);
}

template <supported_fp_type T>
std::pair<T, T> taylor_adaptive<T>::get_dtime() const
{
    return {m_i_data->m_time.hi, m_i_data->m_time.lo};
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::get_state() const
{
    return m_i_data->m_state;
}

template <supported_fp_type T>
const T *taylor_adaptive<T>::get_state_data() const
{
    return m_i_data->m_state.data();
}

template <supported_fp_type T>
std::ranges::subrange<typename std::vector<T>::iterator> taylor_adaptive<T>::get_state_range()
{
    return std::ranges::subrange(m_i_data->m_state.begin(), m_i_data->m_state.end());
}

template <supported_fp_type T>
T *taylor_adaptive<T>::get_state_data()
{
    return m_i_data->m_state.data();
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::get_pars() const
{
    return m_i_data->m_pars;
}

template <supported_fp_type T>
const T *taylor_adaptive<T>::get_pars_data() const
{
    return m_i_data->m_pars.data();
}

template <supported_fp_type T>
std::ranges::subrange<typename std::vector<T>::iterator> taylor_adaptive<T>::get_pars_range()
{
    return std::ranges::subrange(m_i_data->m_pars.begin(), m_i_data->m_pars.end());
}

template <supported_fp_type T>
T *taylor_adaptive<T>::get_pars_data()
{
    return m_i_data->m_pars.data();
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::get_tc() const
{
    return m_i_data->m_tc;
}

template <supported_fp_type T>
T taylor_adaptive<T>::get_last_h() const
{
    return m_i_data->m_last_h;
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::get_d_output() const
{
    return m_i_data->m_d_out;
}

template <supported_fp_type T>
bool taylor_adaptive<T>::with_events() const
{
    return static_cast<bool>(m_i_data->m_ed_data);
}

template <supported_fp_type T>
const std::vector<typename taylor_adaptive<T>::t_event_t> &taylor_adaptive<T>::get_t_events() const
{
    if (!m_i_data->m_ed_data) [[unlikely]] {
        throw std::invalid_argument("No events were defined for this integrator");
    }

    return m_i_data->m_ed_data->m_tes;
}

template <supported_fp_type T>
const std::vector<std::optional<std::pair<T, T>>> &taylor_adaptive<T>::get_te_cooldowns() const
{
    if (!m_i_data->m_ed_data) [[unlikely]] {
        throw std::invalid_argument("No events were defined for this integrator");
    }

    return m_i_data->m_ed_data->m_te_cooldowns;
}

template <supported_fp_type T>
const std::vector<typename taylor_adaptive<T>::nt_event_t> &taylor_adaptive<T>::get_nt_events() const
{
    if (!m_i_data->m_ed_data) [[unlikely]] {
        throw std::invalid_argument("No events were defined for this integrator");
    }

    return m_i_data->m_ed_data->m_ntes;
}

template <supported_fp_type T>
// NOLINTNEXTLINE(bugprone-exception-escape)
const std::vector<std::pair<expression, expression>> &taylor_adaptive<T>::get_sys() const noexcept
{
    return (m_i_data->m_vsys.index() == 0) ? std::get<0>(m_i_data->m_vsys) : std::get<1>(m_i_data->m_vsys).get_sys();
}

template <supported_fp_type T>
void taylor_adaptive<T>::set_time(T t)
{
    // NOTE: the time cannot be changed if the integrator is stepping/propagating as this would mess up the internal
    // time keeping logic in the propagate_*() functions.
    detail::taylor_adaptive_check_busy(m_i_data->m_busy, "set_time");

    if constexpr (std::is_same_v<T, mppp::real>) {
        t.prec_round(this->get_prec());
    }

    // Reset the cooldowns and the event signs.
    reset_cooldowns();
    reset_event_signs();

    m_i_data->m_time = detail::dfloat<T>(std::move(t));
}

template <supported_fp_type T>
void taylor_adaptive<T>::set_dtime(T hi, T lo)
{
    // NOTE: the time cannot be changed if the integrator is stepping/propagating as this would mess up the internal
    // time keeping logic in the propagate_*() functions.
    detail::taylor_adaptive_check_busy(m_i_data->m_busy, "set_dtime");

    if constexpr (std::is_same_v<T, mppp::real>) {
        hi.prec_round(this->get_prec());
        lo.prec_round(this->get_prec());
    }

    // Check the components.
    detail::dtime_checks(hi, lo);

    // Reset the cooldowns and the event signs.
    reset_cooldowns();
    reset_event_signs();

    m_i_data->m_time = normalise(detail::dfloat<T>(std::move(hi), std::move(lo)));
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::update_d_output(T time, bool rel_time)
{
    // NOTE: here it is not necessary to run the precision
    // check on the state/params, as they are never used
    // in the computation.

    if constexpr (std::is_same_v<T, mppp::real>) {
        time.prec_round(this->get_prec());
    }

    // NOTE: "time" needs to be translated
    // because m_d_out_f expects a time coordinate
    // with respect to the starting time t0 of
    // the *previous* timestep.
    if (rel_time) {
        // Time coordinate relative to the current time.
        const auto h = m_i_data->m_last_h + std::move(time);

        m_i_data->m_ta_jit_data->m_d_out_f(m_i_data->m_d_out.data(), m_i_data->m_tc.data(), &h);
    } else {
        // Absolute time coordinate.
        const auto h = std::move(time) - (m_i_data->m_time - m_i_data->m_last_h);

        m_i_data->m_ta_jit_data->m_d_out_f(m_i_data->m_d_out.data(), m_i_data->m_tc.data(), &h.hi);
    }

    return m_i_data->m_d_out;
}

template <supported_fp_type T>
void taylor_adaptive<T>::check_variational(const char *fname) const
{
    if (!is_variational()) [[unlikely]] {
        throw std::invalid_argument(
            fmt::format("The function '{}()' cannot be invoked on non-variational integrators", fname));
    }
}

// Helper to fetch the stepper function from m_llvm_state.
template <supported_fp_type T>
void taylor_adaptive<T>::assign_stepper(bool with_events)
{
    HEYOKA_TAYLOR_COPY_FROM_I_DATA(m_compact_mode);
    HEYOKA_TAYLOR_CREF_FROM_I_DATA(m_ta_jit_data);

    auto &m_step_f = m_ta_jit_data->m_step_f;
    auto &m_llvm_state = m_ta_jit_data->m_llvm_state;

    if (with_events) {
        if (m_compact_mode) {
            m_step_f = reinterpret_cast<detail::ta_jit_data<T>::c_step_f_e_t>(
                std::get<1>(m_llvm_state).jit_lookup("step_e"));
        } else {
            m_step_f
                = reinterpret_cast<detail::ta_jit_data<T>::step_f_e_t>(std::get<0>(m_llvm_state).jit_lookup("step_e"));
        }
    } else {
        if (m_compact_mode) {
            m_step_f
                = reinterpret_cast<detail::ta_jit_data<T>::c_step_f_t>(std::get<1>(m_llvm_state).jit_lookup("step"));
        } else {
            m_step_f = reinterpret_cast<detail::ta_jit_data<T>::step_f_t>(std::get<0>(m_llvm_state).jit_lookup("step"));
        }
    }
}

template <supported_fp_type T>
const std::vector<expression> &taylor_adaptive<T>::get_vargs() const
{
    check_variational(__func__);

    return std::get<1>(m_i_data->m_vsys).get_vargs();
}

template <supported_fp_type T>
std::uint32_t taylor_adaptive<T>::get_vorder() const
{
    check_variational(__func__);

    return std::get<1>(m_i_data->m_vsys).get_order();
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::eval_taylor_map_impl(tm_input_t s)
{
    check_variational("eval_taylor_map");

    // Check the shape of s.
    //
    // NOTE: this check is redundant with the checks already performed by cfunc, but it provides better UX.
    const auto nvargs = std::get<1>(m_i_data->m_vsys).get_vargs().size();
    if (s.extent(0) != nvargs) [[unlikely]] {
        throw std::invalid_argument(fmt::format("Unable to compute the Taylor map: the input range of values has a "
                                                "size of {}, but the number of variational arguments is {}",
                                                s.extent(0), nvargs));
    }

    if constexpr (std::is_same_v<T, mppp::real>) {
        for (std::uint32_t i = 0; i < s.extent(0); ++i) {
            if (s(i).get_prec() != this->get_prec()) [[unlikely]] {
                throw std::invalid_argument(
                    fmt::format("Unable to compute the Taylor map: the input value at index {} has a precision of "
                                "{}, but the expected precision instead is {}",
                                i, s(i).get_prec(), this->get_prec()));
            }
        }

        // Run the data precision check, as we will need to read
        // from the state vector.
        this->data_prec_check();
    }

    // Run the compiled function.
    assert(m_i_data->m_vsys_data); // LCOV_EXCL_LINE
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    auto &vsys_data = *m_i_data->m_vsys_data;
    vsys_data.m_tm_cfunc(vsys_data.m_tm_output, s, kw::pars = m_i_data->m_state);

    return vsys_data.m_tm_output;
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::eval_taylor_map(std::initializer_list<T> il)
{
    return eval_taylor_map(std::ranges::subrange(il.begin(), il.end()));
}

template <supported_fp_type T>
const std::vector<T> &taylor_adaptive<T>::get_tstate() const
{
    check_variational(__func__);

    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    return m_i_data->m_vsys_data->m_tm_output;
}

template <supported_fp_type T>
std::pair<std::uint32_t, std::uint32_t> taylor_adaptive<T>::get_vslice(std::uint32_t order) const
{
    check_variational(__func__);

    const auto &dt = std::get<1>(m_i_data->m_vsys).get_dtens();

    const auto rng = dt.get_derivatives(order);

    return {
        boost::numeric_cast<std::uint32_t>(dt.index_of(rng.begin())),
        boost::numeric_cast<std::uint32_t>(dt.index_of(rng.end())),
    };
}

template <supported_fp_type T>
std::pair<std::uint32_t, std::uint32_t> taylor_adaptive<T>::get_vslice(std::uint32_t component,
                                                                       std::uint32_t order) const
{
    check_variational(__func__);

    const auto &dt = std::get<1>(m_i_data->m_vsys).get_dtens();

    const auto rng = dt.get_derivatives(component, order);

    return {
        boost::numeric_cast<std::uint32_t>(dt.index_of(rng.begin())),
        boost::numeric_cast<std::uint32_t>(dt.index_of(rng.end())),
    };
}

template <supported_fp_type T>
const dtens::sv_idx_t &taylor_adaptive<T>::get_mindex(std::uint32_t i) const
{
    check_variational(__func__);

    const auto &dt = std::get<1>(m_i_data->m_vsys).get_dtens();

    if (i >= dt.size()) [[unlikely]] {
        throw std::invalid_argument(fmt::format("Cannot fetch the multiindex of the derivative at index {}: the index "
                                                "is not less than the total number of derivatives ({})",
                                                i, dt.size()));
    }

    return (dt.begin() + boost::numeric_cast<decltype(dt.begin() - dt.begin())>(i))->first;
}

// Explicit instantiations.
// NOLINTBEGIN
#define HEYOKA_TAYLOR_ADAPTIVE_INST(F)                                                                                 \
    template class HEYOKA_DLL_PUBLIC detail::taylor_adaptive_base<F, taylor_adaptive<F>>;                              \
    template class HEYOKA_DLL_PUBLIC taylor_adaptive<F>;
// NOLINTEND

HEYOKA_TAYLOR_ADAPTIVE_INST(float)
HEYOKA_TAYLOR_ADAPTIVE_INST(double)

#if defined(HEYOKA_HAVE_LONG_DOUBLE)

HEYOKA_TAYLOR_ADAPTIVE_INST(long double)

#endif

#if defined(HEYOKA_HAVE_REAL128)

HEYOKA_TAYLOR_ADAPTIVE_INST(mppp::real128)

#endif

HEYOKA_TAYLOR_ADAPTIVE_INST(mppp::real)

#undef HEYOKA_TAYLOR_ADAPTIVE_INST

HEYOKA_END_NAMESPACE

#undef HEYOKA_TAYLOR_REF_FROM_I_DATA
#undef HEYOKA_TAYLOR_CREF_FROM_I_DATA
#undef HEYOKA_TAYLOR_COPY_FROM_I_DATA
