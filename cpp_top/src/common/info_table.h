// info_table.h -- the Info CHOP channels and the Info DAT rows of a TOP, as two tables.
//
// The number of channels and rows follows from the tables. Networks find a channel or a row by
// its name or by its index: add new ones at the end of the table, and do not rename any.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "CPlusPlus_Common.h"
#include "info_page.h"

namespace cudalink::common {

template <class Top> struct InfoChannel {
    const char* name;
    float (*value)(const Top& top);
};

template <class Top> struct InfoRow {
    const char* name;
    void (*show)(const Top& top, TD::OP_String* text);
};

template <class Top, size_t N> constexpr int32_t num_info_channels(const InfoChannel<Top> (&)[N]) {
    return static_cast<int32_t>(N);
}

template <class Top, size_t N>
void show_info_channel(const InfoChannel<Top> (&channels)[N], const Top& top, int32_t index,
                       TD::OP_InfoCHOPChan* chan) {
    if (index < 0 || index >= num_info_channels(channels)) {
        return;
    }
    chan->name->setString(channels[index].name);
    chan->value = channels[index].value(top);
}

// The rows of the table, then "version" and "build" (info_page.h).
template <class Top, size_t N> constexpr int32_t num_info_rows(const InfoRow<Top> (&)[N]) {
    return static_cast<int32_t>(N) + kNumBuildInfoDATRows;
}

template <class Top, size_t N>
void show_info_row(const InfoRow<Top> (&rows)[N], const Top& top, int32_t index,
                   TD::OP_InfoDATEntries* entries) {
    constexpr auto kOwnRows = static_cast<int32_t>(N);
    if (index < 0) {
        return;
    }
    if (index >= kOwnRows) {
        fillBuildInfoDATRow(index - kOwnRows, entries);
        return;
    }
    entries->values[0]->setString(rows[index].name);
    rows[index].show(top, entries->values[1]);
}

// A whole 64-bit number. The Info CHOP is float32 and shows a counter mod 2^24 only.
inline void show_number(TD::OP_String* text, uint64_t number) {
    text->setString(std::to_string(number).c_str());
}

} // namespace cudalink::common
