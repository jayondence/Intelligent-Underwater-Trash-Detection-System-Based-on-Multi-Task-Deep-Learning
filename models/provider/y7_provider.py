import os, sys, importlib
import torch
import torch.nn as nn
from typing import Optional, List

Y7_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'yolov7'))
if not os.path.isdir(Y7_ROOT):
    raise FileNotFoundError(f"未找到 yolov7 源码目录：{Y7_ROOT}，请确认 yolov7 子目录存在")

if Y7_ROOT not in sys.path:
    sys.path.insert(0, Y7_ROOT)

try:
    y7_yolo = importlib.import_module('yolov7.models.yolo')
    y7_common = importlib.import_module('yolov7.models.common')
    y7_exp = importlib.import_module('yolov7.models.experimental')
    # utils 子模块（若 yolov7 版本使用 utils）
    try:
        y7_utils_general = importlib.import_module('yolov7.utils.general')
        y7_utils_torch = importlib.import_module('yolov7.utils.torch_utils')
    except Exception:
        y7_utils_general = None
        y7_utils_torch = None


    sys.modules['models.yolo'] = y7_yolo
    sys.modules['models.common'] = y7_common
    sys.modules['models.experimental'] = y7_exp

    if y7_utils_general:
        sys.modules['utils.general'] = y7_utils_general
    if y7_utils_torch:
        sys.modules['utils.torch_utils'] = y7_utils_torch
except Exception as e:
    raise RuntimeError(f"无法导入并绑定 yolov7 子模块：{e}. 请检查 Y7_ROOT 是否正确并且 yolov7 包可 import")

from yolov7.models.experimental import attempt_load

class Y7FeatureProvider(nn.Module):
    def __init__(self, 
                 ckpt_path: str, 
                 device: str = 'cpu', 
                 freeze: bool = True,
                 det_head = None,
                 expected_in_channels = None,
                 verbose = False,
                 permanent_hook = True):
        super().__init__()
        self.y7 = attempt_load(ckpt_path, map_location=device)
        self.y7.eval()

        
        self._latest_feats: Optional[List[torch.Tensor]] = None
        self._probed = False
        self._hook = None  # 保存永久 hook handle
        self.permanent_hook = permanent_hook
        self.verbose = verbose

        self.det_head = det_head
        self.expected_in_channels: Optional[List[int]] = expected_in_channels

        if self.det_head is not None and self.expected_in_channels is None:
            inferred = []
            for name in ['pred_p3', 'pred_p4', 'pred_p5']:
                m = getattr(self.det_head, name, None)
                in_ch = None
                if isinstance(m, nn.Conv2d):
                    in_ch = int(m.weight.shape[1])
                elif m is not None:
                    for mm in m.modules():
                        if isinstance(mm, nn.Conv2d):
                            in_ch = int(mm.weight.shape[1])
                            break
                if in_ch is not None:
                    inferred.append(in_ch)
            if len(inferred) == 3:
                self.expected_in_channels = inferred
                if self.verbose:
                    print(f"[Y7FeatureProvider] 期望输入通道推断: {self.expected_in_channels}")

        if freeze:
            bad_params = []
            for module in self.y7.modules():
                for name, param in list(module._parameters.items()):
                    if param is None:
                        continue
                    try:
                        param.requires_grad = False
                    except RuntimeError:
                        bad_params.append(f"{module.__class__.__name__}.{name}")
                        new_p = nn.Parameter(param.detach(), requires_grad=False)
                        module._parameters[name] = new_p
            if bad_params and self.verbose:
                print(f"[Y7FeatureProvider] 替换并冻结了非叶子参数：{len(bad_params)} 个，示例：{bad_params[:10]}")

        try:
            self.detect = self.y7.model[-1]
        except Exception as e:
            raise RuntimeError(f"无法定位 Detect 模块：{e}")

        # === MODIFIED ===
        # probe 与选择逻辑保持，略微调整以返回 list(torch.Tensor)
    def _probe_all_modules(self, x: torch.Tensor):
        captures = {}
        handles = []

        def make_hook(idx):
            def hook(module, inputs, outputs):
                captures[idx] = outputs
            return hook

        for i, m in enumerate(self.y7.model):
            try:
                handles.append(m.register_forward_hook(make_hook(i)))
            except Exception:
                pass

        with torch.no_grad():
            _ = self.y7(x)

        for h in handles:
            try:
                h.remove()
            except Exception:
                pass

        return captures

    def _select_best_candidate(self, captures: dict):
        best = None
        best_idx = None
        best_score = -1

        
        # 优先选择：某模块输出 list/tuple，前 3 项均为 4D tensor
        for idx, outputs in captures.items():
            try:
                if isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
                    first_three = outputs[:3]
                    if all(isinstance(t, torch.Tensor) and t.dim() == 4 for t in first_three):
                        shapes = [t.shape for t in first_three]
                        areas = [s[-2] * s[-1] for s in shapes]
                        score = float(sum(areas))
                        if score > best_score:
                            best_score = score
                            best = list(first_three)
                            best_idx = idx
            except Exception:
                continue

        if best is not None:
            return best, best_idx

        # 回退：分桶选面积最大的三个不同面积特征（但无法建立永久 hook）
        area_buckets = {}
        for idx, outputs in captures.items():
            try:
                if isinstance(outputs, (list, tuple)):
                    for t in outputs:
                        if isinstance(t, torch.Tensor) and t.dim() == 4:
                            area = int(t.shape[-2]) * int(t.shape[-1])
                            area_buckets.setdefault(area, []).append(t)
                else:
                    if isinstance(outputs, torch.Tensor) and outputs.dim() == 4:
                        area = int(outputs.shape[-2]) * int(outputs.shape[-1])
                        area_buckets.setdefault(area, []).append(outputs)
            except Exception:
                continue

        if not area_buckets:
            return None, None

        unique_areas = sorted(area_buckets.keys(), reverse=True)
        if len(unique_areas) < 3:
            return None, None

        chosen = []
        for area in unique_areas[:3]:
            candidates = area_buckets[area]
            best_t = max(candidates, key=lambda t: int(t.shape[1]) if isinstance(t, torch.Tensor) else 0)
            chosen.append(best_t)

        return chosen, None

    def _register_permanent_hook(self, idx: int):
        if idx is None or self._hook is not None:
            return
        try:
            target_module = self.y7.model[idx]
        except Exception:
            return

        
        def hook(module, inputs, outputs):
            try:
                if isinstance(outputs, (list, tuple)) and len(outputs) >= 3:
                    first_three = outputs[:3]
                    if all(isinstance(t, torch.Tensor) and t.dim() == 4 for t in first_three):
                        self._latest_feats = list(first_three)
                        return
                # 若不符合，清空以触发回退逻辑
                self._latest_feats = None
            except Exception:
                self._latest_feats = None

        try:
            self._hook = target_module.register_forward_hook(hook)
        except Exception:
            self._hook = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        # 首次 probe：捕获候选并建立永久 hook（若可行）
        if not self._probed:
            captures = self._probe_all_modules(x)
            if self.verbose:
                try:
                    print("[Y7FeatureProvider] probe captures keys:", list(captures.keys()))
                except Exception:
                    pass

            best, best_idx = self._select_best_candidate(captures)
            if best is None:
                # 打印少量调试信息（仅 verbose）
                if self.verbose:
                    debug_list = []
                    for k, v in captures.items():
                        if isinstance(v, (list, tuple)):
                            debug_list.append((k, [getattr(t, 'shape', None) for t in v[:3]]))
                        else:
                            debug_list.append((k, getattr(v, 'shape', None)))
                    print("[Y7FeatureProvider] probe 未找到合适候选，样例：", debug_list[:10])
                raise RuntimeError("未捕获到 Detect/neck 的 4D 输入特征，请检查权重与模型结构。")

            self._latest_feats = best
            self._probed = True

            if self.verbose:
                try:
                    print("[Y7FeatureProvider] probed feat shapes:", [t.shape for t in best])
                except Exception:
                    pass

            # 建立永久 hook（后续 batch 不再重复 probe）
            if self.permanent_hook and best_idx is not None:
                self._register_permanent_hook(best_idx)

            # 映射并返回首次结果
            feats_sorted = sorted(
                self._latest_feats,
                key=lambda t: (int(t.shape[1]), int(t.shape[-2]) * int(t.shape[-1])),
                reverse=True
            )
            p3, p4, p5 = feats_sorted[0], feats_sorted[1], feats_sorted[2]
            if self.verbose:
                try:
                    print("[Y7FeatureProvider] final mapped shapes p3,p4,p5:", p3.shape, p4.shape, p5.shape)
                except Exception:
                    pass
            return {"p3": p3, "p4": p4, "p5": p5}

        # 之后：优先使用永久 hook
        self._latest_feats = None
        _ = self.y7(x)  # 若存在永久 hook，会填充 _latest_feats

        feats = self._latest_feats
        if not feats or len(feats) < 3:
            # 永久 hook 不可用时，回退一次性 probe（不打印）
            captures = self._probe_all_modules(x)
            best, _ = self._select_best_candidate(captures)
            if best is None:
                raise RuntimeError("未捕获到 Detect/neck 的 4D 输入特征，请检查权重与模型结构。")
            feats = best

        feats_sorted = sorted(
            feats,
            key=lambda t: (int(t.shape[1]), int(t.shape[-2]) * int(t.shape[-1])),
            reverse=True
        )
        p3, p4, p5 = feats_sorted[0], feats_sorted[1], feats_sorted[2]
        return {"p3": p3, "p4": p4, "p5": p5}