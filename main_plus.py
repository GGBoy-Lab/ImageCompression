import os
import glob
import time
import rasterio
from rasterio.windows import Window
from osgeo import gdal
from tqdm import tqdm
from Percent_Stretch_tif import seamless_enhance_tif


def split_and_compress_tiles(src_path, output_dir, tile_size=20000):
    """
    使用滑窗将大图切片，并在写入时直接应用 ZSTD + Predictor=2 压缩
    """
    os.makedirs(output_dir, exist_ok=True)

    with rasterio.open(src_path) as src:
        width = src.width
        height = src.height
        meta = src.meta.copy()

        extra_tags = {}
        if src.profile.get('photometric'):
            extra_tags['photometric'] = src.profile['photometric']
        ns = src.tags(ns='IMAGE_STRUCTURE')
        for k in ('ICC_PROFILE', 'SOURCE_COLOR_SPACE', 'COLORSPACE'):
            if k in ns:
                extra_tags[k.lower()] = ns[k]

        windows = []
        for i in range(0, width, tile_size):
            for j in range(0, height, tile_size):
                w = min(tile_size, width - i)
                h = min(tile_size, height - j)
                windows.append((i, j, Window(i, j, w, h)))

        print(f"准备切片... 图像尺寸: {width}x{height}, 将切分为 {len(windows)} 个切片。")

        for i, j, window in tqdm(windows, desc="1. 切片并无损压缩"):
            tile_path = os.path.join(output_dir, f"tile_{i}_{j}.tif")

            if os.path.exists(tile_path):
                continue

            transform = rasterio.windows.transform(window, src.transform)
            tile_meta = meta.copy()
            tile_meta.update({
                'height': window.height,
                'width': window.width,
                'transform': transform,
                'compress': 'zstd',
                'zstd_level': 15,
                'predictor': 2,
                'tiled': True,
                'blockxsize': 512,
                'blockysize': 512,
                'bigtiff': 'YES'
            })
            if 'photometric' in extra_tags:
                tile_meta['photometric'] = extra_tags['photometric']

            data = src.read(window=window)
            with rasterio.open(tile_path, 'w', **tile_meta) as dst:
                dst.write(data)
                if 'icc_profile' in extra_tags:
                    dst.update_tags(ns='IMAGE_STRUCTURE', ICC_PROFILE=extra_tags['icc_profile'])


def merge_tiles_by_vrt(tile_dir, final_output_path):
    """
    利用 GDAL VRT 技术，将成百上千个切片无缝拼接，并导出最终的无损大图
    """
    tile_files = glob.glob(os.path.join(tile_dir, "*.tif"))
    if not tile_files:
        raise FileNotFoundError("未找到任何切片文件！")

    print(f"\n2. 正在为 {len(tile_files)} 个切片建立虚拟栅格索引 (VRT)...")
    vrt_path = os.path.join(tile_dir, "temp_layout.vrt")

    vrt = gdal.BuildVRT(vrt_path, tile_files)
    vrt = None

    print("3. 开始终极拼接并应用 ZSTD 压缩 (转换为最终 BigTIFF)...")

    creation_options = [
        "COMPRESS=ZSTD",
        "ZSTD_LEVEL=15",
        "PREDICTOR=2",
        "TILED=YES",
        "BIGTIFF=YES",
        "NUM_THREADS=ALL_CPUS"
    ]

    sample_ds = gdal.Open(tile_files[0])
    if sample_ds:
        struct_meta = sample_ds.GetMetadata('IMAGE_STRUCTURE')
        if 'ICC_PROFILE' in struct_meta:
            creation_options.append(f"ICC_PROFILE={struct_meta['ICC_PROFILE']}")
        photometric = sample_ds.GetMetadataItem('PHOTOMETRIC', 'IMAGE_STRUCTURE')
        if photometric:
            creation_options.append(f"PHOTOMETRIC={photometric}")
        sample_ds = None

    translate_options = gdal.TranslateOptions(
        format="GTiff",
        creationOptions=creation_options
    )

    gdal.Translate(final_output_path, vrt_path, options=translate_options)

    print("\n4. 正在清理临时切片文件...")
    os.remove(vrt_path)
    for f in tile_files:
        os.remove(f)
    os.rmdir(tile_dir)
    print("全部完成！最终大图已生成。")



def batch_process(input_dir, output_dir, tile_size=20000, enhance=True, window_size=1024, overlap=256):
    """
    批量处理目录下所有 TIF 图像
    """
    input_files = glob.glob(os.path.join(input_dir, "*.tif")) + glob.glob(os.path.join(input_dir, "*.tiff"))
    if not input_files:
        print(f"在 {input_dir} 下未找到任何 TIF 文件！")
        return

    print(f"共找到 {len(input_files)} 个待处理图像。")
    os.makedirs(output_dir, exist_ok=True)

    total_time = 0
    timings = []

    for idx, input_image in enumerate(input_files, 1):
        basename = os.path.splitext(os.path.basename(input_image))[0]
        final_output = os.path.join(output_dir, f"{basename}_zstd.tif")
        temp_tile_dir = os.path.join(output_dir, f"_temp_{basename}")

        print(f"\n{'='*60}")
        print(f"[{idx}/{len(input_files)}] 正在处理: {os.path.basename(input_image)}")
        print(f"{'='*60}")

        if os.path.exists(final_output):
            print(f"最终文件已存在，跳过: {final_output}")
            continue

        t0 = time.time()
        split_and_compress_tiles(input_image, temp_tile_dir, tile_size=tile_size)
        merge_tiles_by_vrt(temp_tile_dir, final_output)

        if enhance:
            enhanced_output = os.path.join(output_dir, f"{basename}_enhanced.tif")
            if not os.path.exists(enhanced_output):
                print(f"\n5. 正在对压缩影像进行百分比拉伸增强...")
                seamless_enhance_tif(final_output, enhanced_output, window_size=window_size, overlap=overlap)
            else:
                print(f"增强文件已存在，跳过: {enhanced_output}")

        elapsed = time.time() - t0
        total_time += elapsed
        timings.append((os.path.basename(input_image), elapsed))
        print(f"⏱ 本图耗时: {elapsed:.1f} 秒")

    print(f"\n{'='*60}")
    print(f"压缩耗时汇总:")
    for name, t in timings:
        print(f"  {name}: {t:.1f} 秒")
    print(f"  总计: {total_time:.1f} 秒")
    print(f"{'='*60}")
    print(f"\n全部完成！共处理 {len(input_files)} 张图像，输出目录: {output_dir}")


if __name__ == "__main__":
    INPUT_DIR = r"E:\Desktop\test\input2"
    OUTPUT_DIR = r"E:\Desktop\test\output_plus"
    TILE_SIZE = 20000

    batch_process(INPUT_DIR, OUTPUT_DIR, tile_size=TILE_SIZE, enhance=True, window_size=1024, overlap=256)
