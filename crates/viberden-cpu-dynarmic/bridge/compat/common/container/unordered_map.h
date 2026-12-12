// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <functional>
#include <tuple>
#include <unordered_map>

namespace Common {

namespace detail {

template <typename T>
struct HashImpl {
    std::size_t operator()(const T& v) const noexcept {
        return std::hash<T>{}(v);
    }
};

template <typename... Ts>
struct HashImpl<std::tuple<Ts...>> {
    std::size_t operator()(const std::tuple<Ts...>& t) const noexcept {
        std::size_t seed = 0;
        std::apply(
            [&seed](const Ts&... elems) {
                ((seed ^= HashImpl<Ts>{}(elems) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2)), ...);
            },
            t);
        return seed;
    }
};

}  // namespace detail

template <typename Key,
          typename T,
          typename Hash = detail::HashImpl<Key>,
          typename KeyEqual = std::equal_to<Key>,
          typename Allocator = std::allocator<std::pair<const Key, T>>>
using unordered_map = std::unordered_map<Key, T, Hash, KeyEqual, Allocator>;

}  // namespace Common
