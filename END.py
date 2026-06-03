import os
import glob
import time
import rasterio
from rasterio.windows import Window
from osgeo import gdal
from tqdm import tqdm
from Percent_Stretch_tif import seamless_enhance_tif

# 启用 GDAL 异常处理
gdal.UseExceptions()


def has_vertical_crs(srs):
    """检查空间参考是否包含垂直坐标系"""
    if not srs:
        return False

    try:
        # 方法1：检查 WKT 中是否包含垂直坐标系关键字
        wkt = srs.ExportToWkt()
        if 'VERTCRS' in wkt or 'VERT_DATUM' in wkt or 'VDATUM' in wkt or 'VERT_CS' in wkt:
            return True

        # 方法2：尝试获取垂直坐标系名称
        vert_name = srs.GetAttrValue('VERTCS')
        if vert_name:
            return True

        # 方法3：检查是否有垂直基准面
        vert_datum = srs.GetAttrValue('VERT_DATUM')
        if vert_datum:
            return True

        # 方法4：检查 WKT 中是否有垂直坐标系的 UNIT 或 AXIS 定义
        # "unknown" 垂直坐标系可能只包含 UNIT 和 AXIS 信息
        if 'UNIT["metre"' in wkt or 'UNIT["meter"' in wkt:
            # 如果包含米单位，且 WKT 较长（>200字符），很可能包含垂直坐标系
            if len(wkt) > 200:
                return True

        # 方法5：检查是否有垂直方向的 AXIS
        if 'AXIS["Up"' in wkt or 'AXIS["up"' in wkt:
            return True

        return False
    except:
        return False


def copy_complete_projection(src_path, dst_path):
    """从源文件完整复制空间参考（含垂直坐标系）到目标文件"""
    if not (src_path and os.path.exists(src_path)):
        return

    src_ds = gdal.Open(src_path)
    dst_ds = gdal.Open(dst_path, gdal.GA_Update)

    if src_ds and dst_ds:
        # 方法1：复制完整 WKT（包含垂直坐标系的完整定义）
        src_wkt = src_ds.GetProjectionRef()
        if src_wkt:
            print(f"  - 写入完整 WKT 投影（长度: {len(src_wkt)} 字符）")
            dst_ds.SetProjection(src_wkt)

        # 方法2：复制空间参考对象（更可靠，保留垂直坐标系）
        src_srs = src_ds.GetSpatialRef()
        if src_srs:
            print(f"  - 写入 SpatialRef 对象")
            dst_ds.SetSpatialRef(src_srs)

        # 方法3：复制所有元数据域（包括可能包含垂直坐标系信息的自定义域）
        print(f"  - 复制元数据域...")
        for domain in src_ds.GetMetadataDomainList() or []:
            if domain in ('SUBDATASETS',):
                continue
            src_md = src_ds.GetMetadata(domain)
            if src_md:
                dst_ds.SetMetadata(src_md, domain)

        # 确保 GeoTransform 也被复制
        geo_transform = src_ds.GetGeoTransform()
        if geo_transform:
            dst_ds.SetGeoTransform(geo_transform)

        # 显式刷新确保所有更改写入磁盘
        dst_ds.FlushCache()

        print(f"  ✓ 空间参考复制完成")

    if src_ds:
        src_ds = None
    if dst_ds:
        dst_ds = None


def verify_projection(file_path, label=""):
    """验证文件的投影信息"""
    try:
        ds = gdal.Open(file_path)
        if ds:
            wkt = ds.GetProjectionRef()
            srs = ds.GetSpatialRef()

            print(f"\n{label} 投影验证:")
            print(f"  - WKT 长度: {len(wkt) if wkt else 0} 字符")

            if srs:
                # 检查是否包含垂直坐标系
                if has_vertical_crs(srs):
                    print(f"  - ✓ 检测到垂直坐标系")
                else:
                    # 再检查 WKT 字符串
                    if wkt and ('VERTCRS' in wkt or 'VERT_DATUM' in wkt or 'VERT_CS' in wkt):
                        print(f"  - ✓ WKT 中包含垂直坐标系信息")
                    else:
                        # 即使检测函数返回 False，只要 WKT 长度足够，也可能包含垂直坐标系
                        if wkt and len(wkt) > 200:
                            print(f"  - ⚠ 检测函数未识别，但 WKT 较长({len(wkt)}字符)，可能包含垂直坐标系")
                        else:
                            print(f"  - ⚠ 未检测到垂直坐标系")

                # 输出完整的坐标系统信息（前300字符）
                pretty_wkt = srs.ExportToPrettyWkt()
                print(f"  - 坐标系统预览: {pretty_wkt[:300]}...")
            else:
                print(f"  -  SpatialRef 为空")

            ds = None
        else:
            print(f"{label} 无法打开文件进行验证")
    except Exception as e:
        print(f"{label} 验证时出错: {str(e)}")


def split_and_compress_tiles(src_path, output_dir, tile_size=20000):
    """
    使用滑窗将大图切片，并在写入时直接应用 ZSTD + Predictor=2 压缩
    """
    os.makedirs(output_dir, exist_ok=True)

    # 通过 GDAL 获取完整空间参考（包含垂直坐标系）
    src_ds_gdal = gdal.Open(src_path)
    if not src_ds_gdal:
        raise RuntimeError(f"无法打开源文件: {src_path}")

    full_wkt = src_ds_gdal.GetProjectionRef()
    src_srs = src_ds_gdal.GetSpatialRef()

    print(f"源文件空间参考信息:")
    print(f"  - WKT 长度: {len(full_wkt) if full_wkt else 0} 字符")
    if src_srs:
        if has_vertical_crs(src_srs):
            print(f"  - ✓ 包含垂直坐标系")
        else:
            # 再检查 WKT
            if full_wkt and ('VERTCRS' in full_wkt or 'VERT_DATUM' in full_wkt or 'VERT_CS' in full_wkt):
                print(f"  - ✓ WKT 中包含垂直坐标系信息")
            elif full_wkt and len(full_wkt) > 200:
                print(f"  - ⚠ 检测函数未识别，但 WKT 较长({len(full_wkt)}字符)，可能包含垂直坐标系")
            else:
                print(f"  - ⚠ 未检测到垂直坐标系")

    src_ds_gdal = None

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

            # 先写入数据
            with rasterio.open(tile_path, 'w', **tile_meta) as dst:
                dst.write(data)
                if 'icc_profile' in extra_tags:
                    dst.update_tags(ns='IMAGE_STRUCTURE', ICC_PROFILE=extra_tags['icc_profile'])

            # 确保文件完全写入后，用 GDAL 更新完整投影（含垂直坐标系）
            if full_wkt or src_srs:
                tile_ds = gdal.Open(tile_path, gdal.GA_Update)
                if tile_ds:
                    if full_wkt:
                        tile_ds.SetProjection(full_wkt)
                    if src_srs:
                        tile_ds.SetSpatialRef(src_srs)
                    tile_ds.FlushCache()
                    tile_ds = None


def merge_tiles_by_vrt(tile_dir, final_output_path, src_path=None):
    """
    利用 GDAL VRT 技术，将成百上千个切片无缝拼接，并导出最终的无损大图
    """
    tile_files = glob.glob(os.path.join(tile_dir, "*.tif"))
    if not tile_files:
        raise FileNotFoundError("未找到任何切片文件！")

    # 验证所有切片文件是否可读
    valid_tiles = []
    for tf in tile_files:
        try:
            ds = gdal.Open(tf)
            if ds:
                valid_tiles.append(tf)
                ds = None
            else:
                print(f"警告: 跳过损坏的切片文件: {tf}")
        except:
            print(f"警告: 跳过无法读取的切片文件: {tf}")

    if not valid_tiles:
        raise FileNotFoundError("所有切片文件均损坏，无法继续！")

    print(f"\n2. 正在为 {len(valid_tiles)} 个切片建立虚拟栅格索引 (VRT)...")
    vrt_path = os.path.join(tile_dir, "temp_layout.vrt")

    vrt = gdal.BuildVRT(vrt_path, valid_tiles)
    if vrt:
        vrt = None
    else:
        raise RuntimeError("VRT 构建失败！")

    print("3. 开始终极拼接并应用 ZSTD 压缩 (转换为最终 BigTIFF)...")

    creation_options = [
        "COMPRESS=ZSTD",
        "ZSTD_LEVEL=15",
        "PREDICTOR=2",
        "TILED=YES",
        "BIGTIFF=YES",
        "NUM_THREADS=ALL_CPUS"
    ]

    sample_ds = gdal.Open(valid_tiles[0])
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

    result = gdal.Translate(final_output_path, vrt_path, options=translate_options)
    if result:
        result = None
    else:
        raise RuntimeError("GDAL Translate 失败！")

    # 从源文件完整恢复所有空间参考和元数据（含垂直坐标系）
    if src_path and os.path.exists(src_path):
        print("3.5 正在从源文件恢复完整空间参考 (含垂直坐标系)...")
        copy_complete_projection(src_path, final_output_path)

        # 验证最终文件的投影
        verify_projection(final_output_path, "最终输出文件")

    print("\n4. 正在清理临时切片文件...")
    if os.path.exists(vrt_path):
        os.remove(vrt_path)
    for f in valid_tiles:
        if os.path.exists(f):
            os.remove(f)
    if os.path.exists(tile_dir):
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

        print(f"\n{'=' * 60}")
        print(f"[{idx}/{len(input_files)}] 正在处理: {os.path.basename(input_image)}")
        print(f"{'=' * 60}")

        if os.path.exists(final_output):
            print(f"最终文件已存在，跳过: {final_output}")
            continue

        try:
            t0 = time.time()
            split_and_compress_tiles(input_image, temp_tile_dir, tile_size=tile_size)
            merge_tiles_by_vrt(temp_tile_dir, final_output, src_path=input_image)

            if enhance:
                enhanced_output = os.path.join(output_dir, f"{basename}_enhanced.tif")
                if not os.path.exists(enhanced_output):
                    print(f"\n5. 正在对压缩影像进行百分比拉伸增强...")

                    # 获取完整空间参考传给增强函数
                    src_ds = gdal.Open(input_image)
                    full_wkt = src_ds.GetProjectionRef() if src_ds else None
                    src_srs = src_ds.GetSpatialRef() if src_ds else None

                    print(f"传递给增强函数的空间参考:")
                    print(f"  - WKT 长度: {len(full_wkt) if full_wkt else 0} 字符")
                    if src_srs:
                        if has_vertical_crs(src_srs):
                            print(f"  - ✓ 包含垂直坐标系")
                        elif full_wkt and ('VERTCRS' in full_wkt or 'VERT_DATUM' in full_wkt or 'VERT_CS' in full_wkt):
                            print(f"  - ✓ WKT 中包含垂直坐标系信息")
                        elif full_wkt and len(full_wkt) > 200:
                            print(f"  - ⚠ 检测函数未识别，但 WKT 较长({len(full_wkt)}字符)，可能包含垂直坐标系")
                        else:
                            print(f"  - ⚠ 未检测到垂直坐标系")

                    if src_ds:
                        src_ds = None

                    seamless_enhance_tif(final_output, enhanced_output, window_size=window_size, overlap=overlap,
                                         src_wkt=full_wkt, src_srs=src_srs)

                    # 双重保障：再次从源文件完整恢复
                    print("5.5 正在为增强文件恢复完整空间参考 (含垂直坐标系)...")
                    copy_complete_projection(input_image, enhanced_output)

                    # 验证增强文件的投影
                    verify_projection(enhanced_output, "增强输出文件")
                else:
                    print(f"增强文件已存在，跳过: {enhanced_output}")

            elapsed = time.time() - t0
            total_time += elapsed
            timings.append((os.path.basename(input_image), elapsed))
            print(f" 本图耗时: {elapsed:.1f} 秒")
        except Exception as e:
            print(f"错误: 处理 {os.path.basename(input_image)} 时发生异常: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'=' * 60}")
    print(f"压缩耗时汇总:")
    for name, t in timings:
        print(f"  {name}: {t:.1f} 秒")
    print(f"  总计: {total_time:.1f} 秒")
    print(f"{'=' * 60}")
    print(f"\n全部完成！共处理 {len(input_files)} 张图像，输出目录: {output_dir}")


if __name__ == "__main__":
    INPUT_DIR = r"E:\Desktop\test\input2"
    OUTPUT_DIR = r"E:\Desktop\test\output_plus++"
    TILE_SIZE = 20000

    batch_process(INPUT_DIR, OUTPUT_DIR, tile_size=TILE_SIZE, enhance=True, window_size=1024, overlap=256)
