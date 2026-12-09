/** @file ErrorRecorder.h
 *
 * @brief Sample IErrorRecorder implementation shared by OpenRT helpers.
 * @author XDLTek Technologies
 * COPYRIGHT(c) 2020-2022 XDLTek Technologies.
 * ALL RIGHTS RESERVED
 *
 * This is Unpublished Proprietary Source Code of XDLTek Technologies
 */

#ifndef ERROR_RECORDER_H
#define ERROR_RECORDER_H
#include <vector>
#include <mutex>
#include <cstdint>
#include <atomic>
#include <exception>
#include "rpp_runtime.h"

#include "Infer.h"
#include "logger.h"

//!
//! A simple implementation of the IErrorRecorder interface for
//! use by samples. This interface also can be used as a reference
//! implementation.
//! The sample Error recorder is based on a vector that pairs the error
//! code and the error string into a single element. It also uses
//! standard mutex's and atomics in order to make sure that the code
//! works in a multi-threaded environment.
//! SampleErrorRecorder is not intended for use in automotive safety
//! environments.
//!
class SampleErrorRecorder : public infer1::IErrorRecorder
{
    using errorPair = std::pair<infer1::ErrorCode, std::string>;
    using errorStack = std::vector<errorPair>;

    public:
        /// Initialize the SDK error recorder with no stored errors or references.
        SampleErrorRecorder() = default;

        /// Release the resources owned by this SampleErrorRecorder object.
        virtual ~SampleErrorRecorder() noexcept {}

        //! Return the number of stored errors.
        int32_t getNbErrors() const noexcept final
        {
            return mErrorStack.size();
        }

        //! Return the error code for a stored error index.
    infer1::ErrorCode getErrorCode(int32_t errorIdx) const noexcept final
        {
            return indexCheck(errorIdx) ? infer1::ErrorCode::kINVALID_ARGUMENT : (*this)[errorIdx].first;
        };

        //! Return the error description for a stored error index.
        IErrorRecorder::ErrorDesc getErrorDesc(int32_t errorIdx) const noexcept final
        {
            return indexCheck(errorIdx) ? "errorIdx out of range." : (*this)[errorIdx].second.c_str();
        }
        // This class can never overflow since we have dynamic resize via std::vector usage.
        bool hasOverflowed() const noexcept final
        {
            return false;
        }

        // Empty the errorStack.
        void clear() noexcept final
        {
            try
            {
                // grab a lock so that there is no addition while clearing.
                std::lock_guard<std::mutex> guard(mStackLock);
                mErrorStack.clear();
            }
            catch (const std::exception& e)
            {
                sample::gLogFatal << e.what() << std::endl;
            }
        };

        //! Return whether no errors have been recorded.
        bool empty() const noexcept
        {
            return mErrorStack.empty();
        }

        //! Store one OpenRT-style error entry.
        bool reportError(infer1::ErrorCode val, IErrorRecorder::ErrorDesc desc) noexcept final {
            try
            {
                std::lock_guard<std::mutex> guard(mStackLock);
                mErrorStack.push_back(errorPair(val, desc));
            }
            catch(const std::exception& e)
            {
                sample::gLogFatal << e.what() << std::endl;
            }
            // All errors are considered fatal.
            return true;
        }

        // Atomically increment or decrement the ref counter.
        IErrorRecorder::RefCount incRefCount() noexcept final
        {
            return ++mRefCount;
        }
        /// Release one error-recorder reference and return the remaining count.
        IErrorRecorder::RefCount decRefCount() noexcept final
        {
            return --mRefCount;
        }

    private:
        // Simple helper functions.
        const errorPair& operator[](size_t index) const noexcept
        {
            return mErrorStack[index];
        }

        /// Check that an error-record index refers to a stored entry.
        bool indexCheck(int32_t index) const noexcept
        {
            // By converting signed to unsigned, we only need a single check since
            // negative numbers turn into large positive greater than the size.
            size_t sIndex = index;
            return sIndex >= mErrorStack.size();
        }
        // Mutex to hold when locking mErrorStack.
        std::mutex mStackLock;

        // Reference count of the class. Destruction of the class when mRefCount
        // is not zero causes undefined behavior.
        std::atomic<int32_t> mRefCount{0};

        // The error stack that holds the errors recorded by TensorRT.
        errorStack mErrorStack;
}; // class SampleErrorRecorder
#endif // ERROR_RECORDER_H
