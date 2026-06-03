from osgeo import gdal

src_path = r"E:\Desktop\test\input2\520527001325、1329、1331.tif"
ds = gdal.Open(src_path)

# 获取所有元数据
print("所有元数据域:")
for domain in ds.GetMetadataDomainList():
    if domain != 'SUBDATASETS':
        md = ds.GetMetadata(domain)
        if md:
            print(f"\n[{domain}]")
            for k, v in md.items():
                print(f"  {k}: {v}")

# 尝试读取GeoKey信息
print("\n\n尝试读取GeoTIFF GeoKeys:")
geokeys = ds.GetMetadata('GEOLOCATION')
if geokeys:
    for k, v in geokeys.items():
        print(f"  {k}: {v}")

# 检查是否有其他空间参考信息
print("\n\n检查GDAL_METADATA:")
gdal_md = ds.GetMetadata('xml:GDAL_METADATA')
if gdal_md:
    print(gdal_md)

ds = None
