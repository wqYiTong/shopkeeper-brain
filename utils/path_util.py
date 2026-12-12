"""
路径工具：算出"项目根目录"。

为什么需要它？
    项目里到处要用绝对路径（doc/ 在哪、output/ 在哪、logs/ 在哪）。
    如果每个文件都写死 "D:\\code\\shopkeeper-brain"，
    那么项目换个位置（或者别人 clone 到别的盘）就全崩了。

    所以只在这里算一次，其他地方一律 `from utils.path_util import PROJECT_ROOT`。

怎么算的？
    本文件的位置是：  <项目根>/utils/path_util.py
    Path(__file__)                 → <项目根>/utils/path_util.py
    Path(__file__).parent          → <项目根>/utils      （parent  = 上一级）
    Path(__file__).parent.parent   → <项目根>            （parent.parent = 上两级）

    因为 path_util.py 在 utils/ 里面，所以往上两级就是项目根。

注意：.parent 只能一级一级往上走。要往上 N 级，写 N 次 .parent 很啰嗦，
    所以下面用 parents[N] 的写法（parents[0] 等于 .parent，parents[1] 等于 .parent.parent）。
"""
from pathlib import Path

# 往上两级：utils/path_util.py → utils → 项目根
PROJECT_ROOT: Path = Path(__file__).parents[1]

# 常用目录，统一在这里定义，避免各处硬编码
DOC_DIR: Path = PROJECT_ROOT / "doc"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

if __name__ == "__main__":
    # 直接运行这个文件，可以看到算出来的路径对不对：
    #   .venv\Scripts\python.exe utils\path_util.py
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("DOC_DIR      =", DOC_DIR)
    print("OUTPUT_DIR   =", OUTPUT_DIR)
    print("项目根存在吗 :", PROJECT_ROOT.exists())
