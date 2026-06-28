import json
import shutil
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


"""
=================================================
点云抽样，高斯不抽样：生长动画分块脚本

输入：
  assets/model_gaussian.ply

输出：
  assets/growth/manifest.json
  assets/growth/point_chunks/points_000.ply ...
  assets/growth/splat_chunks/splat_000.ply ...

核心逻辑：
  point_chunks：抽样，轻量点云
  splat_chunks：不抽样，完整原版高斯

这样：
  点云只是视觉引导，可以轻一点
  高斯必须保持完整原版效果
=================================================
"""


BASE_DIR = Path(__file__).resolve().parent

INPUT_PLY = BASE_DIR / "assets" / "model_gaussian.ply"
OUTPUT_DIR = BASE_DIR / "assets" / "growth"

# 分成多少圈
# 40：文件少一点，加载更稳
# 60：生长更细腻
# 80：更丝滑，但文件更多
CHUNKS = 60

# 点云总抽样数量
# 注意：只影响 point_chunks，不影响高斯质量
# 100_000：很轻
# 200_000：推荐
# 500_000：点云更密，但加载更慢
POINT_TOTAL_MAX = 200_000

# 生长模式
# center：从中心向外
# x：沿 X 方向
# y：沿 Y 方向
# z：沿 Z 方向
GROW_MODE = "center"

# 是否反向
REVERSE_ORDER = False


def print_header(title):
    print("")
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_input_file():
    if not INPUT_PLY.exists():
        print_header("错误：找不到输入文件")
        print(f"当前脚本正在寻找：{INPUT_PLY}")
        print("")
        print("请确认文件结构是：")
        print(r"D:\Project\split_center.py")
        print(r"D:\Project\assets\model_gaussian.ply")
        raise FileNotFoundError(INPUT_PLY)


def inspect_gaussian_ply(vertex):
    names = set(vertex.dtype.names)

    required_basic = [
        "x", "y", "z"
    ]

    required_gaussian = [
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3"
    ]

    print_header("PLY 字段检查")
    print(f"完整高斯数量：{len(vertex):,}")
    print(f"字段数量：{len(vertex.dtype.names)}")
    print("字段列表：")
    for name in vertex.dtype.names:
        print(f" - {name}")

    missing_basic = [name for name in required_basic if name not in names]
    missing_gaussian = [name for name in required_gaussian if name not in names]

    if missing_basic:
        print("")
        print("严重错误：这个 PLY 缺少 x / y / z，无法处理。")
        print("缺少字段：")
        for name in missing_basic:
            print(f" - {name}")
        raise ValueError("PLY 缺少基础坐标字段")

    if missing_gaussian:
        print("")
        print("严重错误：这个文件不像标准 Gaussian PLY。")
        print("缺少这些高斯字段：")
        for name in missing_gaussian:
            print(f" - {name}")
        print("")
        print("请确认 assets/model_gaussian.ply 是从 model.sog 转出来的 Gaussian PLY。")
        raise ValueError("不是有效的 Gaussian PLY")

    print("")
    print("检查通过：这是可用于拆分的完整 Gaussian PLY。")


def get_point_colors(vertex_data):
    """
    从 Gaussian PLY 里取颜色，用于生成点云块。
    """
    names = vertex_data.dtype.names

    if all(name in names for name in ["red", "green", "blue"]):
        colors = np.vstack([
            vertex_data["red"],
            vertex_data["green"],
            vertex_data["blue"]
        ]).T.astype(np.uint8)

        return colors

    if all(name in names for name in ["f_dc_0", "f_dc_1", "f_dc_2"]):
        SH_C0 = 0.28209479177387814

        rgb = np.stack([
            vertex_data["f_dc_0"],
            vertex_data["f_dc_1"],
            vertex_data["f_dc_2"]
        ], axis=1)

        rgb = rgb * SH_C0 + 0.5
        rgb = np.clip(rgb, 0, 1)

        return (rgb * 255).astype(np.uint8)

    return np.full((len(vertex_data), 3), 255, dtype=np.uint8)


def save_point_cloud(path, vertex_data):
    """
    保存普通点云块。
    点云块可以抽样，所以这里 vertex_data 通常比高斯块小很多。
    """
    colors = get_point_colors(vertex_data)

    out = np.empty(
        len(vertex_data),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )

    out["x"] = vertex_data["x"]
    out["y"] = vertex_data["y"]
    out["z"] = vertex_data["z"]

    out["red"] = colors[:, 0]
    out["green"] = colors[:, 1]
    out["blue"] = colors[:, 2]

    PlyData(
        [PlyElement.describe(out, "vertex")],
        text=False
    ).write(path)


def clean_output_folder():
    if OUTPUT_DIR.exists():
        print_header("清理旧的 growth 文件夹")
        print(f"删除：{OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    point_dir = OUTPUT_DIR / "point_chunks"
    splat_dir = OUTPUT_DIR / "splat_chunks"

    point_dir.mkdir(parents=True, exist_ok=True)
    splat_dir.mkdir(parents=True, exist_ok=True)

    return point_dir, splat_dir


def sort_for_growth(vertex):
    """
    用完整高斯数据计算生长顺序。
    这样点云和高斯的圈层对应关系是对的。
    """
    print_header("计算生长顺序")

    x = np.asarray(vertex["x"], dtype=np.float32)
    y = np.asarray(vertex["y"], dtype=np.float32)
    z = np.asarray(vertex["z"], dtype=np.float32)

    if GROW_MODE == "center":
        cx = float(np.mean(x))
        cy = float(np.mean(y))
        cz = float(np.mean(z))

        print("生长模式：从中心向外")
        print(f"中心点：x={cx:.4f}, y={cy:.4f}, z={cz:.4f}")

        key = (
            (x - cx) ** 2 +
            (y - cy) ** 2 +
            (z - cz) ** 2
        )

    elif GROW_MODE == "x":
        print("生长模式：沿 X 方向")
        key = x

    elif GROW_MODE == "y":
        print("生长模式：沿 Y 方向")
        key = y

    elif GROW_MODE == "z":
        print("生长模式：沿 Z 方向")
        key = z

    else:
        raise ValueError(f"未知 GROW_MODE：{GROW_MODE}")

    print("正在排序完整高斯数据，这一步可能比较慢...")
    order = np.argsort(key)

    if REVERSE_ORDER:
        print("启用反向顺序")
        order = order[::-1]

    print("排序完成")

    return order


def sample_point_indices(indices, max_points_for_this_chunk, rng):
    """
    对当前圈层的点云做抽样。
    注意：这个只影响点云，不影响高斯。
    """
    count = len(indices)

    if count <= max_points_for_this_chunk:
        return indices

    sampled = rng.choice(
        indices,
        size=max_points_for_this_chunk,
        replace=False
    )

    return sampled


def write_chunks(vertex, order, point_dir, splat_dir):
    print_header("写入分块文件")

    chunks = np.array_split(order, CHUNKS)

    # 每一圈点云最多多少点
    point_max_per_chunk = max(1, POINT_TOTAL_MAX // CHUNKS)

    print(f"高斯层：不抽样，完整写入 splat_chunks")
    print(f"点云层：抽样，总数最多约 {POINT_TOTAL_MAX:,}")
    print(f"点云每圈最多约 {point_max_per_chunk:,} 个点")

    rng = np.random.default_rng(42)

    manifest = {
        "count": CHUNKS,
        "source": "model_gaussian.ply",
        "grow_mode": GROW_MODE,
        "reverse": REVERSE_ORDER,
        "point_sampled": True,
        "point_total_max": POINT_TOTAL_MAX,
        "splat_sampled": False,
        "chunks": []
    }

    total_point_written = 0
    total_splat_written = 0

    for i, indices in enumerate(chunks):
        # =========================
        # 1. 高斯块：完整，不抽样
        # =========================
        splat_vertex = vertex[indices]

        # =========================
        # 2. 点云块：从当前高斯圈层里抽样
        # =========================
        point_indices = sample_point_indices(
            indices,
            point_max_per_chunk,
            rng
        )

        point_vertex = vertex[point_indices]

        point_name = f"points_{i:03d}.ply"
        splat_name = f"splat_{i:03d}.ply"

        point_path = point_dir / point_name
        splat_path = splat_dir / splat_name

        # 保存点云块
        save_point_cloud(point_path, point_vertex)

        # 保存完整高斯块
        PlyData(
            [PlyElement.describe(splat_vertex, "vertex")],
            text=False
        ).write(splat_path)

        total_point_written += len(point_vertex)
        total_splat_written += len(splat_vertex)

        manifest["chunks"].append({
            "index": i,
            "point_count": int(len(point_vertex)),
            "splat_count": int(len(splat_vertex)),
            "points": f"./assets/growth/point_chunks/{point_name}",
            "splat": f"./assets/growth/splat_chunks/{splat_name}"
        })

        print(
            f"完成第 {i + 1}/{CHUNKS} 块："
            f"点云 {len(point_vertex):,}，"
            f"高斯 {len(splat_vertex):,}"
        )

    manifest["total_point_count"] = int(total_point_written)
    manifest["total_splat_count"] = int(total_splat_written)

    manifest_path = OUTPUT_DIR / "manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("")
    print(f"manifest.json 已生成：{manifest_path}")
    print(f"点云总数：{total_point_written:,}")
    print(f"高斯总数：{total_splat_written:,}")


def main():
    print_header("开始生成：点云抽样，高斯完整的生长动画分块")

    check_input_file()

    print("正在读取完整 Gaussian PLY：")
    print(INPUT_PLY)

    ply = PlyData.read(INPUT_PLY, mmap=True)
    vertex = ply["vertex"].data

    inspect_gaussian_ply(vertex)

    print_header("重要说明")
    print("点云层会抽样，所以 point_chunks 比较轻。")
    print("高斯层不会抽样，所以 splat_chunks 是完整原版高斯数据。")
    print("最终动画结束时显示的就是完整原版高斯分块。")
    print("如果 model_gaussian.ply 很大，生成和网页加载都会比较慢。")

    point_dir, splat_dir = clean_output_folder()

    order = sort_for_growth(vertex)

    write_chunks(vertex, order, point_dir, splat_dir)

    print_header("全部完成")
    print("现在应该已经生成：")
    print(r"assets\growth\manifest.json")
    print(r"assets\growth\point_chunks\points_000.ply ...")
    print(r"assets\growth\splat_chunks\splat_000.ply ...")
    print("")
    print("下一步：")
    print("1. 运行：python -m http.server 8000")
    print("2. 打开：http://localhost:8000")
    print("3. 点网页里的“只看完整高斯”检查")
    print("4. 再点“播放生长动画”")


if __name__ == "__main__":
    main()