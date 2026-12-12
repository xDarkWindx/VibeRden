// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <memory>

namespace boost {
template <typename T>
using fast_pool_allocator = std::allocator<T>;

template <typename T>
using pool_allocator = std::allocator<T>;
}  // namespace boost
