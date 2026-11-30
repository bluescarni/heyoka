// Copyright 2020-2026 Francesco Biscani (bluescarni@gmail.com), Dario Izzo (dario.izzo@gmail.com)
//
// This file is part of the heyoka library.
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.

#ifndef HEYOKA_FIND_REAL_POLY_ROOTS_HPP
#define HEYOKA_FIND_REAL_POLY_ROOTS_HPP

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <mp++/fwd.hpp>

#include <heyoka/config.hpp>
#include <heyoka/detail/fwd_decl.hpp>
#include <heyoka/detail/llvm_fwd.hpp>
#include <heyoka/detail/visibility.hpp>
#include <heyoka/s11n.hpp>

HEYOKA_BEGIN_NAMESPACE

// Fwd declaration.
template <typename>
class HEYOKA_DLL_PUBLIC_INLINE_CLASS frpr_workspace;

namespace detail
{

// Helper to add a polynomial root finder to an llvm_state.
HEYOKA_DLL_PUBLIC llvm::Function *irr_add_poly_root_finder(const std::string &, llvm_state &, llvm::Type *,
                                                           std::uint32_t);

// Enum describing the type of an interval returned by isolate_real_roots().
//
// NOLINTNEXTLINE(performance-enum-size)
enum class irr_interval_type {
    // The interval may or may not contain real roots.
    undecided,
    // The interval contains exactly one real root.
    isolating,
};

// Struct representing the elements of the list returned by isolate_real_roots().
//
// If the type is 'isolating', there are two possibilities:
//
// - lo<hi: the interval is to be regarded as an open interval (lo, hi) within which a single simple real root is
//   guaranteed to exist;
// - lo==hi: a root exists *exactly* at lo/hi.
//
// For isolating intervals, the direction of the root (that is, the sign of the derivative at the root), if available,
// is given by 'sign'. The sign is guaranteed to be -1 or 1 for lo<hi, while for lo==hi it can also be zero (the
// derivative at the root is exactly zero) or empty (the sign could not be determined).
//
// If the interval type is 'undecided', it means that the real root isolation function could not determine if and how
// many roots exist in the interval. In this case, the interval is to be regarded as a half-open interval [lo, hi) and
// the sign field is empty.
//
// NOTE: see the docs of isolate_real_roots() for the units of lo, hi and sign.
template <typename T>
struct irr_interval {
    T lo{};
    T hi{};
    irr_interval_type type = irr_interval_type::undecided;
    std::optional<int> sign;
};

// Isolate the real roots for a polynomial.
template <typename T>
const std::vector<irr_interval<T>> &isolate_real_roots(frpr_workspace<T> &, std::span<const T>, const T &, const T &);

// Forward declaration of the pimpl implementation of frpr_workspace.
template <typename T>
struct frpr_workspace_impl;

} // namespace detail

// Struct representing a polynomial root returned by find_real_poly_roots().
template <typename T>
struct real_poly_root {
    // The root value.
    T t{};
    // The direction: +1 if the derivative of p(t) is positive at the root, -1 if the derivative is negative, 0 if it is
    // exactly zero. If the sign could not be determined, the value is empty.
    std::optional<int> dir;
};

// Find the real roots of a polynomial within an interval.
template <typename T>
void find_real_poly_roots(std::vector<real_poly_root<T>> &, frpr_workspace<T> &, std::span<const T>, const T &, T = 0);

// Workspace for find_real_poly_roots().
//
// This is an opaque class that encapsulates state required by find_real_poly_roots().
template <typename T>
class HEYOKA_DLL_PUBLIC_INLINE_CLASS frpr_workspace
{
    std::unique_ptr<detail::frpr_workspace_impl<T>> m_impl;

    // Serialisation.
    friend class boost::serialization::access;
    void save(boost::archive::binary_oarchive &, unsigned) const;
    void load(boost::archive::binary_iarchive &, unsigned);
    BOOST_SERIALIZATION_SPLIT_MEMBER()

    // Allow several functions to access the internals of the workspace.
    friend const std::vector<detail::irr_interval<T>> &
    detail::isolate_real_roots<T>(frpr_workspace<T> &, std::span<const T>, const T &, const T &);
    friend void find_real_poly_roots<T>(std::vector<real_poly_root<T>> &, frpr_workspace<T> &, std::span<const T>,
                                        const T &, T);

public:
    frpr_workspace() noexcept;
    explicit frpr_workspace(std::uint32_t, long long = 0, const llvm_state * = nullptr);
    frpr_workspace(const frpr_workspace &);
    frpr_workspace(frpr_workspace &&) noexcept;
    frpr_workspace &operator=(const frpr_workspace &);
    frpr_workspace &operator=(frpr_workspace &&) noexcept;
    ~frpr_workspace();
};

namespace detail
{

// Boost s11n class version history for frpr_workspace:
//
// - 1: added new JIT-compiled function.
inline constexpr int frpr_workspace_s11n_version = 1;

} // namespace detail

HEYOKA_END_NAMESPACE

// Set the Boost s11n class version for frpr_workspace.
BOOST_CLASS_VERSION(heyoka::frpr_workspace<float>, heyoka::detail::frpr_workspace_s11n_version);
BOOST_CLASS_VERSION(heyoka::frpr_workspace<double>, heyoka::detail::frpr_workspace_s11n_version);

#if defined(HEYOKA_HAVE_LONG_DOUBLE)

BOOST_CLASS_VERSION(heyoka::frpr_workspace<long double>, heyoka::detail::frpr_workspace_s11n_version);

#endif

#if defined(HEYOKA_HAVE_REAL128)

BOOST_CLASS_VERSION(heyoka::frpr_workspace<mppp::real128>, heyoka::detail::frpr_workspace_s11n_version);

#endif

BOOST_CLASS_VERSION(heyoka::frpr_workspace<mppp::real>, heyoka::detail::frpr_workspace_s11n_version);

#endif
