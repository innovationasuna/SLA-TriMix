# drawer_open_place grid9 的抽屉柜和番茄

## 上层抽屉 `drawer_upper_h<高度>.urdf`

柜体和抽屉主体用官方 `SlidingBoxDrawer`（EmbodiChain 资源 `SlidingBoxDrawer/`）：外柜 `OuterBox.dae`、`OuterBoxACD.obj` 原样，内抽屉外观 `InnerBox_h<高度>.dae` 是官方 `InnerBox.dae` 去掉官方把手（面板前面补成一整块）再加上新把手。配置里的缩放同官方（x、y 1.0，z 0.35，另乘柜子随机缩放 0.97–1.03）。

把手按真机的黑色 U 形把手做（11-13 用户定：拉柜子的方式要和真机一样）。形状由 Codex 用 Blender 按真机右腕画面拟合（`work/blender_models_r4/drawer_handle/`）：薄板横梁沿拉出方向厚 3 mm、横向宽 114 mm、高 8 mm，两只宽扁支脚各宽 23 mm（中心间距 91 mm、中间净空 68 mm），边缘 0.6 mm 圆角；外观网格 `handle_beam.obj`、`handle_post.obj`、`handle_post_b.obj`（`handle_black.mtl`）按各档位置并进内抽屉的外观 `InnerBox_h<高度>.dae`，作为它的第二种材质（黑色；仿真器对同一连杆上 DAE 之外再加的 `<visual>` 画得不对，所以合成一个），碰撞是同尺寸的盒子（`handle_beam`、`handle_post_a`、`handle_post_b`）。支脚从面板伸出 3 cm（Codex 按画面定的 2 cm 拉长了 1 cm，`work/drawer_impl/retarget/tools/adapt_codex_handle.py`）：官方外柜的顶板和侧板比抽屉面板往前伸 1 cm，所以横梁在外柜前沿外 2 cm，和真机把手在抽屉前 2 cm 的样子一致；只伸 2 cm 时真机抓法的手指会顶到柜顶前沿。

文件名里的数字是横梁中心离桌高度（柜子缩放 1 时，单位 0.1 mm）：`h0825` = 8.25 cm（真机高度，横梁下沿和面板下沿齐平）、`h0875`、`h0925`、`h0975`（高 0.5 / 1.0 / 1.5 cm）。采集时每回合从 `region.json` 的 `handle_heights_cm` 里等概率抽一档，换档时重建抽屉（`grid9_env._choose_handle`）。

其余两处看不见的改动：内抽屉碰撞是官方 `InnerBoxACD.obj` 拆出的 12 个主体凸块（每块一个 `<collision>`；整个文件一个碰撞时会被包成实心，番茄放不进去）；滑轨行程上限 0.20 → 0.10 m（真机抽屉约 9–10 cm 拉到头）。滑轨驱动在 `drawer_layout.apply_layout` 里设：force drive、stiffness 0、damping 5、friction 0.1。下层抽屉（`drawer_background`）直接用官方 URDF，kinematic。

## 番茄 `tomato.urdf`

外观是原来的番茄网格（`tomato -> ../tomato`），整体缩放 0.855–0.945。碰撞是两块：绕竖直轴的 64 边圆柱 `tomato_cylinder35_collision.obj`（缩放 0.9 时直径 35 mm、高 46.7 mm，与外观同高），让夹住时的两指间距接近真机软番茄（真机中位 32 mm）；底部再加一个宽底盘 `tomato_base_disc50x6.obj`（直径 50 mm、高 6 mm，底面和外观底面齐平，左手指尖夹在它上方 1 cm 以上），让番茄像真机的布艺番茄一样坐得住：从 7 cm 高松手、倾斜 0–40° 落进抽屉都会回正（只有细圆柱时 40° 以上全部侧躺，外观沉到抽屉底板下 15–17 mm）。
