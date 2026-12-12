// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <vector>

namespace boost::icl {

template <typename P>
class discrete_interval {
public:
    constexpr discrete_interval() noexcept : first_(1), last_(0) {}
    constexpr discrete_interval(P first, P last) noexcept : first_(first), last_(last) {}

    [[nodiscard]] static constexpr discrete_interval closed(P first, P last) noexcept {
        return discrete_interval(first, last);
    }

    [[nodiscard]] constexpr P lower() const noexcept { return first_; }
    [[nodiscard]] constexpr P upper() const noexcept { return last_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return first_ > last_; }

private:
    P first_;
    P last_;
};

template <typename P>
[[nodiscard]] constexpr bool is_empty(const discrete_interval<P>& interval) noexcept {
    return interval.empty();
}

template <typename P>
[[nodiscard]] constexpr P first(const discrete_interval<P>& interval) noexcept {
    return interval.lower();
}

template <typename P>
[[nodiscard]] constexpr P last(const discrete_interval<P>& interval) noexcept {
    return interval.upper();
}

template <typename P>
class interval_set {
public:
    using interval_type = discrete_interval<P>;
    using const_iterator = typename std::vector<interval_type>::const_iterator;

    void add(const interval_type& interval) {
        if (is_empty(interval)) {
            return;
        }
        intervals_.push_back(interval);
    }

    void insert(const interval_type& interval) { add(interval); }

    void clear() noexcept { intervals_.clear(); }
    [[nodiscard]] bool empty() const noexcept { return intervals_.empty(); }
    [[nodiscard]] const_iterator begin() const noexcept { return intervals_.begin(); }
    [[nodiscard]] const_iterator end() const noexcept { return intervals_.end(); }

private:
    std::vector<interval_type> intervals_;
};

}  // namespace boost::icl
