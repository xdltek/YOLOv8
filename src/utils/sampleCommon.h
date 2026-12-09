/** @file sampleCommon.h
 *
 * @brief IO buffer manager
 * @author XDLTek Technologies
 * COPYRIGHT(c) 2020-2022 XDLTek Technologies.
 * ALL RIGHTS RESERVED
 *
 * This is Unpublished Proprietary Source Code of XDLTek Technologies
 */

#ifndef SAMPLES_COMMON_SAMPLECOMMON_H_
#define SAMPLES_COMMON_SAMPLECOMMON_H_

#include "Infer.h"

#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>

namespace samplesCommon {
inline std::string data_type_to_string(infer1::DataType t) {
    switch (t) {
        case infer1::DataType::kFLOAT:
            return "kFLOAT";
        case infer1::DataType::kHALF:
            return "kHALF";
        case infer1::DataType::kINT8:
            return "kINT8";
        case infer1::DataType::kINT32:
            return "kINT32";
        case infer1::DataType::kUINT32:
            return "kUINT32";
        case infer1::DataType::kBF:
            return "kBF";
        case infer1::DataType::kUINT8:
            return "kUINT8";
        case infer1::DataType::kINT16:
            return "kINT16";
        case infer1::DataType::kUINT16:
            return "kUINT16";
        case infer1::DataType::kBOOL:
            return "kBOOL";
        default:
            return "";
    }
}

inline uint32_t getElementSize(infer1::DataType t) {
    switch (t) {
        case infer1::DataType::kUINT32:
        case infer1::DataType::kINT32:
        case infer1::DataType::kFLOAT:
            return 4;
        case infer1::DataType::kHALF:
        case infer1::DataType::kBF:
        case infer1::DataType::kINT16:
        case infer1::DataType::kUINT16:
            return 2;
        case infer1::DataType::kINT8:
        case infer1::DataType::kUINT8:
        case infer1::DataType::kBOOL:
            return 1;
        default:
            throw std::runtime_error("unsupported data type: " + data_type_to_string(t));
    }
}

inline int64_t volume(const infer1::Dims &d) {
    return std::accumulate(d.d, d.d + d.nbDims, 1, std::multiplies<int64_t>());
}

} // namespace samplesCommon

#endif // SAMPLES_COMMON_SAMPLECOMMON_H_
