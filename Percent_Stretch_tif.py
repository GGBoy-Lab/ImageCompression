import numpy as np
import rasterio
from rasterio.windows import Window
from osgeo import gdal


# 获取有效数据掩膜
def get_valid_data_mask(band_data, nodata_value=0):
    """获取有效数据掩膜，排除黑边和无效值"""
    if nodata_value is not None:
        mask = band_data != nodata_value
    else:
        nonzero_mask = band_data > 0
        if np.any(nonzero_mask):
            valid_data = band_data[nonzero_mask]
            threshold = np.percentile(valid_data, 1)
            mask = band_data > threshold
        else:
            mask = np.ones_like(band_data, dtype=bool)
    return mask


# 百分比拉伸函数
def get_percent_stretch_tile(img_tile, lower_percent=2, upper_percent=98, nodata_value=0):
    """对切片进行百分比拉伸，智能处理黑边区域"""
    res_tile = img_tile.astype(np.float32)

    for b in range(res_tile.shape[0]):
        band_data = res_tile[b]
        valid_mask = get_valid_data_mask(band_data, nodata_value)

        if np.any(valid_mask):
            valid_data = band_data[valid_mask]
            low = np.percentile(valid_data, lower_percent)
            high = np.percentile(valid_data, upper_percent)

            if high > low:
                stretched_data = (band_data - low) * (255.0 / (high - low))
                res_tile[b] = np.clip(stretched_data, 0, 255)

    return res_tile


def detect_image_bounds(src, sample_bands=1):
    """检测图像实际边界，排除黑边区域"""
    h, w = src.height, src.width
    bounds = {'top': 0, 'bottom': h, 'left': 0, 'right': w}

    for i in range(min(sample_bands, src.count)):
        band_data = src.read(i + 1)
        nonzero_rows = np.any(band_data > 0, axis=1)
        nonzero_cols = np.any(band_data > 0, axis=0)

        row_indices = np.where(nonzero_rows)[0]
        col_indices = np.where(nonzero_cols)[0]

        if len(row_indices) > 0:
            bounds['top'] = max(bounds['top'], row_indices[0])
            bounds['bottom'] = min(bounds['bottom'], row_indices[-1] + 1)
        if len(col_indices) > 0:
            bounds['left'] = max(bounds['left'], col_indices[0])
            bounds['right'] = min(bounds['right'], col_indices[-1] + 1)

    return bounds


def create_weight_mask(window_size):
    """创建一个中心权重高、边缘权重低的遮罩，用于无缝融合"""
    mask_1d = np.linspace(0, 1, window_size // 2)
    mask_1d = np.concatenate([mask_1d, mask_1d[::-1]])

    if len(mask_1d) < window_size:
        mask_1d = np.insert(mask_1d, window_size // 2, 1.0)

    mask_2d = np.outer(mask_1d, mask_1d)
    return mask_2d.astype(np.float32)


def seamless_enhance_tif(input_path, output_path, window_size=1024, overlap=256, src_wkt=None, src_srs=None):
    """
    全覆盖重叠滑窗增强，保留空间坐标
    :param overlap: 重叠像素宽度
    :param src_wkt: 包含垂直坐标系的完整 WKT 字符串
    :param src_srs: GDAL 空间参考对象（包含垂直坐标系）
    """
    stride = window_size - overlap

    with rasterio.open(input_path) as src:
        profile = src.profile.copy()
        profile.update(dtype=rasterio.uint8, count=src.count, nodata=None)

        h, w = src.height, src.width
        bands = src.count

        accumulator = np.zeros((bands, h, w), dtype=np.float32)
        weight_sum = np.zeros((h, w), dtype=np.float32)

        base_mask = create_weight_mask(window_size)

        def get_coords(total_size, win_size, step):
            coords = list(range(0, total_size - win_size, step))
            coords.append(total_size - win_size)
            return sorted(list(set(coords)))

        y_coords = get_coords(h, window_size, stride)
        x_coords = get_coords(w, window_size, stride)

        print(f"开始处理: {w}x{h}, 窗口总数: {len(y_coords) * len(x_coords)}")

        for y in y_coords:
            for x in x_coords:
                rw = Window(x, y, window_size, window_size)
                tile = src.read(window=rw).astype(np.float32)
                enhanced_tile = get_percent_stretch_tile(tile)

                accumulator[:, y:y + window_size, x:x + window_size] += enhanced_tile * base_mask
                weight_sum[y:y + window_size, x:x + window_size] += base_mask

                print(f"进度: 正在处理块 ({x}, {y})", end='\r')

        print("\n正在生成最终图像...")
        weight_sum[weight_sum == 0] = 1.0

        for b in range(bands):
            accumulator[b] /= weight_sum

        final_img = np.clip(accumulator, 0, 255).astype(np.uint8)

        # 先写入数据
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(final_img)

    # 确保文件完全写入后，用 GDAL 更新完整投影（含垂直坐标系）
    if src_wkt or src_srs:
        print("正在写入完整空间参考 (含垂直坐标系)...")
        dst_ds = gdal.Open(output_path, gdal.GA_Update)
        if dst_ds:
            if src_wkt:
                dst_ds.SetProjection(src_wkt)
            if src_srs:
                dst_ds.SetSpatialRef(src_srs)
            dst_ds = None
        else:
            print(f"警告: 无法打开 {output_path} 写入投影信息")

    print(f"成功！结果保存在: {output_path}")


if __name__ == "__main__":
    seamless_enhance_tif(
        r"E:\Desktop\tif\test\520526001499.tif",
        r"E:\Desktop\tif\seamless_output.tif",
        window_size=1024,
        overlap=512
    )
