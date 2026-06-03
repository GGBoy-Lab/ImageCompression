"""
TIF 图像批量压缩与增强 API 服务
===============================
提供基于 ZSTD 无损压缩 + 百分比拉伸增强的 REST API。
支持异步任务模式：提交任务 → 轮询状态 → 下载结果。

启动方式: uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import os
import uuid
import time
import glob
import logging
import threading
import traceback
from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from END import (
    split_and_compress_tiles,
    merge_tiles_by_vrt,
    copy_complete_projection,
)
from Percent_Stretch_tif import seamless_enhance_tif
from osgeo import gdal

# ── 日志配置 ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("tif_api")

# ── FastAPI 应用 ──────────────────────────────────────────────
app = FastAPI(
    title="TIF 图像批量压缩与增强服务",
    description="对超大 TIF 影像进行 ZSTD 无损压缩，可选百分比拉伸增强",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 常量 ──────────────────────────────────────────────────────
TEMP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_api_temp")
os.makedirs(TEMP_ROOT, exist_ok=True)

# 并发控制：最多同时处理 2 个任务，避免内存溢出
EXECUTOR = ThreadPoolExecutor(max_workers=2)


# ══════════════════════════════════════════════════════════════
#  数据模型
# ══════════════════════════════════════════════════════════════

class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BatchCompressRequest(BaseModel):
    """批量压缩请求（JSON body）"""
    input_dir: str = Field(..., description="输入目录（扫描其中所有 .tif/.tiff）")
    output_dir: str = Field(..., description="输出目录")
    tile_size: int = Field(20000)
    enhance: bool = Field(True)
    window_size: int = Field(1024)
    overlap: int = Field(256)


class TaskInfo(BaseModel):
    """任务信息"""
    task_id: str
    status: TaskStatus
    progress: int = Field(0, ge=0, le=100)
    message: str = ""
    input_path: str = ""
    output_files: List[str] = []
    error: Optional[str] = None
    created_at: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_seconds: Optional[float] = None


class TaskSubmitResponse(BaseModel):
    task_id: str
    status: TaskStatus


class HealthResponse(BaseModel):
    status: str
    active_tasks: int
    uptime_seconds: float


# ══════════════════════════════════════════════════════════════
#  任务管理器
# ══════════════════════════════════════════════════════════════

class TaskManager:
    """线程安全的内存任务管理器"""

    def __init__(self):
        self._lock = threading.Lock()
        self._tasks: Dict[str, dict] = {}
        self._start_time = time.time()

    def create(self, input_path: str) -> str:
        task_id = uuid.uuid4().hex[:12]
        now = datetime.now().isoformat()
        with self._lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "status": TaskStatus.PENDING.value,
                "progress": 0,
                "message": "任务已创建",
                "input_path": input_path,
                "output_files": [],
                "error": None,
                "created_at": now,
                "started_at": None,
                "finished_at": None,
                "elapsed_seconds": None,
            }
        return task_id

    def update(self, task_id: str, **kwargs):
        with self._lock:
            if task_id in self._tasks:
                self._tasks[task_id].update(kwargs)

    def get(self, task_id: str) -> Optional[dict]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_all(self) -> List[dict]:
        with self._lock:
            return list(self._tasks.values())

    @property
    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for t in self._tasks.values()
                if t["status"] in (TaskStatus.PENDING.value, TaskStatus.PROCESSING.value)
            )

    @property
    def uptime(self) -> float:
        return time.time() - self._start_time


task_manager = TaskManager()


# ══════════════════════════════════════════════════════════════
#  核心处理逻辑（供后台线程调用）
# ══════════════════════════════════════════════════════════════

def process_batch(
        task_id: str,
        input_dir: str,
        output_dir: str,
        tile_size: int,
        enhance: bool,
        window_size: int,
        overlap: int,
):
    """后台批量处理目录下所有 TIF 文件"""
    try:
        task_manager.update(
            task_id,
            status=TaskStatus.PROCESSING.value,
            started_at=datetime.now().isoformat(),
            message="扫描输入目录...",
        )

        input_files = (
                glob.glob(os.path.join(input_dir, "*.tif"))
                + glob.glob(os.path.join(input_dir, "*.tiff"))
        )
        if not input_files:
            raise FileNotFoundError(f"在 {input_dir} 下未找到任何 TIF 文件")

        total = len(input_files)
        task_manager.update(task_id, progress=5, message=f"找到 {total} 个文件，开始处理...")

        t_start = time.time()
        all_output_files = []

        for idx, input_image in enumerate(input_files, 1):
            task_manager.update(
                task_id,
                progress=5 + int(90 * idx / total),
                message=f"[{idx}/{total}] 处理 {os.path.basename(input_image)}",
            )

            basename = os.path.splitext(os.path.basename(input_image))[0]
            final_output = os.path.join(output_dir, f"{basename}_zstd.tif")
            temp_tile_dir = os.path.join(output_dir, f"_temp_{basename}_{task_id[:6]}")

            if os.path.exists(final_output):
                all_output_files.append(final_output)
                continue

            split_and_compress_tiles(input_image, temp_tile_dir, tile_size=tile_size)
            merge_tiles_by_vrt(
                temp_tile_dir,
                final_output,
                src_path=input_image,
            )
            all_output_files.append(final_output)

            if enhance:
                enhanced_output = os.path.join(output_dir, f"{basename}_enhanced.tif")
                if not os.path.exists(enhanced_output):
                    src_ds = gdal.Open(input_image)
                    full_wkt = src_ds.GetProjectionRef() if src_ds else None
                    src_srs = src_ds.GetSpatialRef() if src_ds else None
                    if src_ds:
                        src_ds = None

                    seamless_enhance_tif(
                        final_output, enhanced_output,
                        window_size=window_size, overlap=overlap,
                        src_wkt=full_wkt, src_srs=src_srs,
                    )
                    copy_complete_projection(input_image, enhanced_output)
                all_output_files.append(enhanced_output)

        elapsed = time.time() - t_start
        task_manager.update(
            task_id,
            status=TaskStatus.COMPLETED.value,
            progress=100,
            message=f"全部完成，共处理 {total} 个文件",
            output_files=all_output_files,
            finished_at=datetime.now().isoformat(),
            elapsed_seconds=round(elapsed, 1),
        )
        logger.info(f"批量任务 {task_id} 完成，共 {total} 文件，耗时 {elapsed:.1f}s")

    except Exception as e:
        error_detail = traceback.format_exc()
        logger.error(f"批量任务 {task_id} 失败:\n{error_detail}")
        task_manager.update(
            task_id,
            status=TaskStatus.FAILED.value,
            progress=0,
            message=f"处理失败: {str(e)}",
            error=error_detail,
            finished_at=datetime.now().isoformat(),
        )


# ══════════════════════════════════════════════════════════════
#  API 端点
# ══════════════════════════════════════════════════════════════

@app.get("/api/health", response_model=HealthResponse, tags=["系统"])
def health_check():
    """健康检查"""
    return HealthResponse(
        status="ok",
        active_tasks=task_manager.active_count,
        uptime_seconds=round(task_manager.uptime, 1),
    )


# ── 批量压缩：JSON body ──────────────────────────────────────

@app.post("/api/batch-compress", response_model=TaskSubmitResponse, tags=["压缩"])
def submit_batch_compress(req: BatchCompressRequest):
    """
    提交批量压缩任务（异步，JSON body）

    curl -X POST http://localhost:8000/api/batch-compress \
      -H "Content-Type: application/json" \
      -d '{"input_dir":"E:/test/input","output_dir":"E:/test/output"}'
    """
    if not os.path.isdir(req.input_dir):
        raise HTTPException(status_code=404, detail=f"输入目录不存在: {req.input_dir}")

    os.makedirs(req.output_dir, exist_ok=True)
    task_id = task_manager.create(req.input_dir)

    EXECUTOR.submit(
        process_batch,
        task_id,
        req.input_dir,
        req.output_dir,
        req.tile_size,
        req.enhance,
        req.window_size,
        req.overlap,
    )

    logger.info(f"批量压缩任务已提交: {task_id}, 目录: {req.input_dir}")
    return TaskSubmitResponse(task_id=task_id, status=TaskStatus.PENDING)


# ── 批量压缩：极简 form-data ─────────────────────────────────

@app.post("/api/batch-compress/simple", response_model=TaskSubmitResponse, tags=["压缩"])
def submit_batch_compress_simple(
        input_dir: str = Form(..., description="输入目录（扫描其中所有 .tif/.tiff）"),
        output_dir: str = Form(..., description="输出目录"),
        enhance: bool = Form(True),
):
    """
    批量压缩极简接口 — 兼容 form-data

    Apifox 传参示例:
      input_dir:  E:\Desktop\test\input2
      output_dir: E:\Desktop\test\output_batch
    """
    if not os.path.isdir(input_dir):
        raise HTTPException(status_code=404, detail=f"输入目录不存在: {input_dir}")

    os.makedirs(output_dir, exist_ok=True)
    task_id = task_manager.create(input_dir)

    EXECUTOR.submit(
        process_batch,
        task_id, input_dir, output_dir,
        tile_size=20000, enhance=enhance, window_size=1024, overlap=256,
    )

    logger.info(f"批量压缩任务已提交(simple): {task_id}, 目录: {input_dir}")
    return TaskSubmitResponse(task_id=task_id, status=TaskStatus.PENDING)


# ── 任务查询 / 下载 / 取消 ────────────────────────────────────

@app.get("/api/status/{task_id}", response_model=TaskInfo, tags=["任务"])
def get_task_status(task_id: str):
    """查询任务状态与进度"""
    task = task_manager.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
    return TaskInfo(**task)


@app.get("/api/tasks", response_model=List[TaskInfo], tags=["任务"])
def list_tasks(limit: int = 50):
    """列出最近的任务"""
    all_tasks = task_manager.get_all()
    sorted_tasks = sorted(all_tasks, key=lambda t: t["created_at"], reverse=True)
    return [TaskInfo(**t) for t in sorted_tasks[:limit]]


@app.get("/api/download/{task_id}/{filename}", tags=["下载"])
def download_result(task_id: str, filename: str):
    """下载处理完成的文件"""
    task = task_manager.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

    if task["status"] != TaskStatus.COMPLETED.value:
        raise HTTPException(
            status_code=400,
            detail=f"任务尚未完成，当前状态: {task['status']}",
        )

    if filename not in [os.path.basename(f) for f in task["output_files"]]:
        raise HTTPException(status_code=404, detail=f"输出文件不存在: {filename}")

    file_path = None
    for f in task["output_files"]:
        if os.path.basename(f) == filename:
            file_path = f
            break

    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="文件已被清理或不存在")

    return FileResponse(
        file_path,
        media_type="image/tiff",
        filename=filename,
    )


@app.delete("/api/task/{task_id}", tags=["任务"])
def cancel_task(task_id: str):
    """取消/清理任务"""
    task = task_manager.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

    if task["status"] == TaskStatus.PROCESSING.value:
        task_manager.update(task_id, status=TaskStatus.CANCELLED.value, message="用户取消")
        return {"message": "任务已标记取消（正在运行的任务无法立即中断）"}
    else:
        task_manager.update(task_id, status=TaskStatus.CANCELLED.value)
        return {"message": "任务已取消"}


# ══════════════════════════════════════════════════════════════
#  启动入口
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
