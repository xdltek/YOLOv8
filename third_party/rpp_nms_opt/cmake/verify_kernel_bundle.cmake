if(NOT DEFINED KERNEL_C OR NOT EXISTS "${KERNEL_C}")
    message(FATAL_ERROR "Unified NMS kernel C artifact is missing: ${KERNEL_C}")
endif()

file(READ "${KERNEL_C}" KERNEL_CONTENT)
set(EXPECTED_KERNELS
    nms_bucket_identify
    nms_bitonic_sort
    nms_bitonic_post_iou_score_suppress_u8
    nms_bitonic_pre_count
    nms_count_scores
    nms_input_padding
    nms_input_padding_tail
    opt_vector_cvt_32_16
    nms_u16_bucket_top1_score_index
    nms_u16_bitonic_pre_iou_box_gather
    nms_u16_bitonic_selected_box_gather
    nms_u16_bitonic_box_scores_gather
    nms_u16_bitonic_finalize
    nms_u16_iou_class_agnostic
    nms_u16_iou_class_aware
    nms_u16_iou_class_agnostic_u8
    nms_u16_iou_class_aware_u8
    nms_u16_bitonic_post_iou_score_suppress
    nms_u32_bucket_top1_score_index
    nms_u32_bucket_top1_box_gather
    nms_u32_bitonic_pre_iou_box_gather
    nms_u32_bitonic_selected_box_gather
    nms_u32_bitonic_box_scores_gather
    nms_u32_bitonic_finalize
    nms_u32_iou_class_agnostic_u8
    nms_u32_iou_class_aware_u8)

foreach(KERNEL IN LISTS EXPECTED_KERNELS)
    string(FIND "${KERNEL_CONTENT}" "section(\".text.${KERNEL}\")" TEXT_POSITION)
    string(FIND "${KERNEL_CONTENT}" "section(\".rpp.info.${KERNEL}\")" INFO_POSITION)
    if(TEXT_POSITION EQUAL -1 OR INFO_POSITION EQUAL -1)
        message(FATAL_ERROR "Unified NMS kernel bundle is missing ${KERNEL}")
    endif()
endforeach()
