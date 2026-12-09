if(NOT EXISTS "${KERNEL_C}")
    message(FATAL_ERROR "Project NMS kernel bundle missing: ${KERNEL_C}")
endif()
file(READ "${KERNEL_C}" _content)
set(_expected
    yolov8_rpp_nms_bucket_identify
    yolov8_rpp_nms_bitonic_sort
    yolov8_rpp_nms_bitonic_post_iou_score_suppress_u8
    yolov8_rpp_nms_bitonic_pre_count
    yolov8_rpp_nms_count_scores
    yolov8_rpp_nms_input_padding
    yolov8_rpp_nms_input_padding_tail
    yolov8_rpp_opt_vector_cvt_32_16
    yolov8_rpp_nms_u16_bucket_top1_score_index
    yolov8_rpp_nms_u16_bitonic_pre_iou_box_gather
    yolov8_rpp_nms_u16_bitonic_selected_box_gather
    yolov8_rpp_nms_u16_bitonic_box_scores_gather
    yolov8_rpp_nms_u16_bitonic_finalize
    yolov8_rpp_nms_u16_iou_class_agnostic
    yolov8_rpp_nms_u16_iou_class_aware
    yolov8_rpp_nms_u16_iou_class_agnostic_u8
    yolov8_rpp_nms_u16_iou_class_aware_u8
    yolov8_rpp_nms_u16_bitonic_post_iou_score_suppress
    yolov8_rpp_nms_u32_bucket_top1_score_index
    yolov8_rpp_nms_u32_bucket_top1_box_gather
    yolov8_rpp_nms_u32_bitonic_pre_iou_box_gather
    yolov8_rpp_nms_u32_bitonic_selected_box_gather
    yolov8_rpp_nms_u32_bitonic_box_scores_gather
    yolov8_rpp_nms_u32_bitonic_finalize
    yolov8_rpp_nms_u32_iou_class_agnostic_u8
    yolov8_rpp_nms_u32_iou_class_aware_u8
)
foreach(_kernel IN LISTS _expected)
    string(FIND "${_content}" "section(\".text.${_kernel}\")" _text)
    string(FIND "${_content}" "section(\".rpp.info.${_kernel}\")" _info)
    if(_text EQUAL -1 OR _info EQUAL -1)
        message(FATAL_ERROR "Missing project kernel ${_kernel}")
    endif()
endforeach()
