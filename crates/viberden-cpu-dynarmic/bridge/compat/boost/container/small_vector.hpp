// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <vector>

namespace boost::container {

template <typename T, std::size_t N>
using small_vector = std::vector<T>;

}  // namespace boost::container
