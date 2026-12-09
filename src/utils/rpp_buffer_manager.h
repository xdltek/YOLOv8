/** @file rpp_buffer_manager.h
 *
 * @brief IO buffer manager
 * @author XDLTek Technologies
 * COPYRIGHT(c) 2020-2022 XDLTek Technologies.
 * ALL RIGHTS RESERVED
 *
 * This is Unpublished Proprietary Source Code of XDLTek Technologies
 */

#ifndef OPENRT_CORE_BUILDER_BUFFER_MANAGER_H_
#define OPENRT_CORE_BUILDER_BUFFER_MANAGER_H_

#include "sampleCommon.h"
#include "rpp_runtime.h"

#include <cstddef>
#include <memory>
#include <new>
#include <vector>

namespace samplesCommon {

class RppBufferManager {
public:
    static constexpr std::size_t kINVALID_SIZE_VALUE = ~std::size_t{0};

    explicit RppBufferManager(std::shared_ptr<infer1::IEngine> engine)
        : engine_(std::move(engine))
    {
        const auto count = static_cast<std::size_t>(engine_->getNbBindings());
        owned_.reserve(count);
        bindings_.reserve(count);
        sizes_.reserve(count);
        for (int index = 0; index < engine_->getNbBindings(); ++index) {
            const auto bytes = static_cast<std::size_t>(
                volume(engine_->getBindingDimensions(index))) *
                getElementSize(engine_->getBindingDataType(index));
            void* buffer = nullptr;
            if (rtMalloc(&buffer, bytes) != rtSuccess || buffer == nullptr) {
                throw std::bad_alloc();
            }
            owned_.emplace_back(buffer);
            bindings_.push_back(buffer);
            sizes_.push_back(bytes);
        }
    }

    // The stage planner can bind aligned offsets into a guarded DDR allocation.
    std::vector<void*>& getDeviceBindings() { return bindings_; }

    void* getDeviceBuffer(const std::string& name) const
    {
        const int index = engine_->getBindingIndex(name.c_str());
        return index < 0 ? nullptr : bindings_[static_cast<std::size_t>(index)];
    }

    std::size_t size(const std::string& name) const
    {
        const int index = engine_->getBindingIndex(name.c_str());
        return index < 0 ? kINVALID_SIZE_VALUE : sizes_[static_cast<std::size_t>(index)];
    }

private:
    struct FreeDevice {
        void operator()(void* buffer) const { rtFree(buffer); }
    };

    std::shared_ptr<infer1::IEngine> engine_;
    std::vector<std::unique_ptr<void, FreeDevice>> owned_;
    std::vector<void*> bindings_;
    std::vector<std::size_t> sizes_;
};

} // namespace samplesCommon

#endif // OPENRT_RPP_BUFFER_MANAGER_H_
