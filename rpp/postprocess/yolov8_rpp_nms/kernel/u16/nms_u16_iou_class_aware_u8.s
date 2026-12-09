.param .u16 iou_threshold
.param .u32 left_up_x
.param .u32 left_up_y
.param .u32 right_down_x
.param .u32 right_down_y
.param .u32 area
.param .u32 class_id
.param .u32 matrix
.param .u32 matrix_column_size
.param .u32 matrix_column_offset

// U8 matrix variant of iou_class_aware.
// Geometry, class and predicate math are identical to the U16 kernel; only
// the matrix store uses the byte-enabled memory-port form.

LDPARAM.U16 [tbDim.x], S0
LDPARAM.U16 [tbDim.y], S1
LDPARAM.U16 [tid_xyz], S2
CFGXYZ S0, S1, S2
MMOV 0, DVA
MOVE.U32 0, VAB
##
COPY VAB, IAB
COPY VAB, ICD
COPYEXT VAB, IEF
COPYEXT VAB, IGH
##
LDPARAM.U32 [left_up_x], DS1
LDPARAM.U32 [left_up_y], DS2
LDPARAM.U32 [right_down_x], DS3
LDPARAM.U32 [right_down_y], DS4
LDPARAM.U32 [area], DS5
LDPARAM.U32 [class_id], DS6
LDPARAM.U32 [matrix], DS7
LDPARAM.U32 [matrix_column_size], DS8
LDPARAM.U32 [matrix_column_offset], DS9
MOVE.U16 0x0002, S26
MOVE.U16 0x0001, S27
MOVE.U16 0x0000, S24
MUL.U16.WIDE S29, S26, DS10
MUL.U16.WIDE S29, S27, DS11
MUL.U32.LOW DS11, DS8, DS11
ADD.U32 DS11, DS9, DS11
ADD.U32 DS7, DS11, DS11
LOADCONT DS1, MB
COPY MB, IA
##
ADD.U32 DS1, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
MAX.F16 IA, MA, VA
##
COPY VA, IA
LOADCONT DS3, MB
COPY MB, ID
##
ADD.U32 DS3, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
MIN.F16 ID, MA, VA
##
SUB.F16 VA, IA, VA
##
MAX.F16 VA, 0, VA
##
COPY VA, IA
LOADCONT DS2, MB
COPY MB, IB
##
ADD.U32 DS2, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
MAX.F16 IB, MA, VA
##
COPY VA, IB
LOADCONT DS4, MB
COPY MB, ID
##
ADD.U32 DS4, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
MIN.F16 ID, MA, VA
##
SUB.F16 VA, IB, VA
##
MAX.F16 VA, 0, VA
##
MUL.F16 IA, VA, VA
##
COPY VA, IB
LOADCONT DS5, MB
COPY MB, ID
##
ADD.U32 DS5, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
ADD.F16 ID, MA, VA
##
SUB.F16 VA, IB, VA
##
COPY VA, IC
// DS12 aliases S24:S25, so load the threshold only after the last DS12 address temporary.
LDPARAM.U16 [iou_threshold], S25
MOVE.U16 S25, VA
##
MUL.F16 VA, IC, VA
##
CMP.F16.GT IB, VA, VA
##
COPY VA, ID
CMP.F16.GT IC, 0, VA
##
AND.U16 ID, VA, VA
##
COPY VA, ID
##
LDPARAM.U32 [tid_base], DS1
LDPARAM.U32 [tid_depack], DS13
LOADCONT DS1, MB
DECTID.X MB, DS13, VA
##
COPYEXT VA, IE
LOAD [DS6 + (VA << 1)], MA
COPY MA, IA
##
ADD.U32 DS6, DS10, DS12
MMOV DS12, DVA
##
LOAD [DVA], MA
CMP.U16.EQ IA, MA, VA
##
AND.U16 ID, VA, VA
##
STORECONT.BEN DS11, VA
##
