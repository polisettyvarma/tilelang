#pragma once

// Work-group rasterization for T.use_swizzle: the same panel walks as
// tl_templates/cuda/threadblock_swizzle.h, over SYCL work-group indices
// (dimension 2 is x, 1 is y, 0 is z).

#include "common.h"

namespace tl {

struct BlockIndex {
  unsigned int x, y, z;
};

template <int panel_width>
TL_DEVICE BlockIndex rasterization2DRow(const sycl::nd_item<3> &item) {
  const unsigned int grid_x = item.get_group_range(2);
  const unsigned int grid_y = item.get_group_range(1);
  const unsigned int block_idx = item.get_group(2) + item.get_group(1) * grid_x;
  const unsigned int grid_size = grid_x * grid_y;
  const unsigned int panel_size = panel_width * grid_x;
  const unsigned int panel_offset = block_idx % panel_size;
  const unsigned int panel_idx = block_idx / panel_size;
  const unsigned int total_panel = (grid_size + panel_size - 1) / panel_size;
  const unsigned int stride =
      panel_idx + 1 < total_panel
          ? panel_width
          : (grid_size - panel_idx * panel_size) / grid_x;
  const unsigned int col_idx = (panel_idx & 1)
                                   ? grid_x - 1 - panel_offset / stride
                                   : panel_offset / stride;
  const unsigned int row_idx = panel_offset % stride + panel_idx * panel_width;
  return {col_idx, row_idx, static_cast<unsigned int>(item.get_group(0))};
}

template <int panel_width>
TL_DEVICE BlockIndex rasterization2DColumn(const sycl::nd_item<3> &item) {
  const unsigned int grid_x = item.get_group_range(2);
  const unsigned int grid_y = item.get_group_range(1);
  const unsigned int block_idx = item.get_group(2) + item.get_group(1) * grid_x;
  const unsigned int grid_size = grid_x * grid_y;
  const unsigned int panel_size = panel_width * grid_y;
  const unsigned int panel_offset = block_idx % panel_size;
  const unsigned int panel_idx = block_idx / panel_size;
  const unsigned int total_panel = (grid_size + panel_size - 1) / panel_size;
  const unsigned int stride =
      panel_idx + 1 < total_panel
          ? panel_width
          : (grid_size - panel_idx * panel_size) / grid_y;
  const unsigned int row_idx = (panel_idx & 1)
                                   ? grid_y - 1 - panel_offset / stride
                                   : panel_offset / stride;
  const unsigned int col_idx = panel_offset % stride + panel_idx * panel_width;
  return {col_idx, row_idx, static_cast<unsigned int>(item.get_group(0))};
}

} // namespace tl
