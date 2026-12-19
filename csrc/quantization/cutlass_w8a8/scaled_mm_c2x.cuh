#pragma once
#include <stddef.h>
#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>

// clang-format will break include orders
// clang-format off
#include "hctlass/hctlass_ex.h"
#include "hctlass/half.h"
#include "hctlass/layout/matrix.h"
#include "hctlass/epilogue/thread/scale_type.h"
#include "hctlass/util/command_line.h"

#include "core/math.hpp"
#include "cutlass_extensions/common.hpp"
// clang-format on