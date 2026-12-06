# 解决 Ubuntu 安装 Intel GPU 驱动时的依赖版本冲突问题

在 Ubuntu/Debian 系统上使用 `apt install` 安装 Intel GPU 计算运行时组件（`intel-level-zero-gpu` 和 `intel-opencl-icd`）时，如果遇到如下报错：

> `下列软件包有未满足的依赖关系：`  
> `intel-level-zero-gpu : 依赖: libigdgmm12 (>= 22.3.5) 但是它将不会被安装`  
> `intel-opencl-icd : 依赖: libigdgmm12 (>= 22.3.5) 但是它将不会被安装`  
> `E: 无法修正错误，因为您要求某些软件包保持现状，就是它们破坏了软件包间的依赖关系。`

这是因为系统默认软件源中的 `libigdgmm12` 版本过低，无法满足新版驱动组件的依赖要求。请按以下两种方法依次排查解决。

---

## 方法一：添加 Intel 官方 GPG 密钥与软件源（最推荐）

如果你之前还没有添加 Intel 官方的 GPU 计算软件源，或者源配置不完整，直接通过系统默认源安装就会报此错误。

### 1. 安装必要工具并添加 Intel 官方密钥
在终端中依次执行以下命令：
```bash
sudo apt update
sudo apt install -y gpg-agent wget
wget -qO - https://repositories.intel.com/gpu/intel-graphics.key | sudo gpg --dearmor --output /usr/share/keyrings/intel-graphics.gpg
```
* **验证方法**：终端无报错返回提示符，且 `/usr/share/keyrings/intel-graphics.gpg` 文件已生成。

### 2. 添加对应系统版本的 Intel GPU 软件源
首先查看你当前系统的版本代号（例如 `jammy` 对应 Ubuntu 22.04，`noble` 对应 Ubuntu 24.04）：
```bash
lsb_release -cs
```

然后添加对应的软件源（以下以 **Ubuntu 22.04 (`jammy`)** 为例；如果你是 24.04，请将命令中的 `jammy` 替换为 `noble`）：
```bash
echo "deb [arch=amd64,i386 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu jammy client" | sudo tee /etc/apt/sources.list.d/intel-gpu-jammy.list
```
* **验证方法**：执行 `cat /etc/apt/sources.list.d/intel-gpu-*.list`，确认终端能打印出刚才写入的 URL 地址。

### 3. 更新软件源列表并重新安装
```bash
sudo apt update
sudo apt install -y intel-opencl-icd intel-level-zero-gpu level-zero
```
* **验证方法**：终端不再提示“未满足的依赖关系”，最后显示 `正在设置 intel-level-zero-gpu...` 且无 `E:` 开头的报错。

---

## 方法二：使用 `aptitude` 自动解决依赖冲突

如果你确定已经配置了正确的软件源，可能是本地已有旧版本的冲突包阻止了升级，可以使用 `aptitude` 工具自动计算并执行降级/升级方案。

### 1. 安装并运行 `aptitude`
```bash
sudo apt install -y aptitude
sudo aptitude install intel-level-zero-gpu intel-opencl-icd
```

### 2. 交互式选择依赖解决方案
1. `aptitude` 给出的**第一个方案**通常是“保持现状（不安装任何包）”，此时请在终端输入 **`n`** 并回车拒绝。
2. 随后它会给出**第二个方案**（通常会自动升级 `libigdgmm12` 到 `>= 22.3.5` 的版本）。
3. 确认屏幕显示的方案中包含升级 `libigdgmm12` 后，输入 **`y`** 并回车确认执行安装。

* **最终验证**：安装完成后，运行 `clinfo`（若未安装可执行 `sudo apt install -y clinfo`），若能正常输出 Intel GPU 的设备信息，即表示配置成功。