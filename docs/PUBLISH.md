# 发布到 GitHub

本地 Git 仓库目录是 aircraft-yolo。只发布这个目录的 Git 快照，避免把父目录中的原始工作区、软件设置和执行日志一起上传。

1. 阅读 NOTICE.md，确认非商业数据的署名和相同方式共享要求、模型及代码许可与课程公开范围。
2. 在 GitHub 创建一个空仓库，不初始化 README 或许可文件。建议名称为 aircraft-yolo。首次上传可选择 Private，再按需调整。
3. 从本工程根目录运行以下命令。将 YOUR_ACCOUNT 换成自己的 GitHub 用户名。

~~~bash
git status
git remote -v
git remote add origin https://github.com/YOUR_ACCOUNT/aircraft-yolo.git
git push -u origin main
~~~

本地仓库已含初始提交。若使用 ZIP 解压版，ZIP 不包含 .git，在第三步前先执行 git init -b main、git add . 和 git commit -m "Initial project snapshot"。请使用 Git 客户端推送，保留 .github/workflows/check.yml 等隐藏文件。不需要把整个 ZIP 上传成单个仓库文件。

原始训练环境的绝对路径、运行时配置、临时缓存、重复数据集副本、切片、优化器断点和本地账号信息均不在发布清单中。更新实验后，请先执行 python -m unittest discover -s tests -v，并检查 git status 和 git diff --cached --stat。
