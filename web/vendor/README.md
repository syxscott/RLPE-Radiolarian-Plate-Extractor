# 本地前端 vendor

本目录只保存 RLPE 标注工作台运行时需要的官方发行文件；页面不访问 CDN。

| 依赖 | 版本 | 本地文件 | SHA-256 |
| --- | --- | --- | --- |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/pdf.min.mjs` | `3a88402882cfa3e7e72c2c9b5149f52f0f88baf1c5b62aa11a41abdbc2072440` |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/pdf.worker.min.mjs` | `1e64c8240e54735ec5913b37acd5134747799cb8c6bb3777c70adbc01232d2aa` |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/LICENSE` | `0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594` |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/cmaps/` | `f79f55e2765bb9656f9abeec040dc1989f24257396f9eef5b127e08117604ed3`（目录汇总） |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/wasm/` | `9bdfc669e048767e58cdfac4c614c6f989af01206753c0c304663c0ba5b4c0d0`（目录汇总） |
| Mozilla PDF.js (`pdfjs-dist`) | 6.5.438 | `pdfjs/standard_fonts/` | `b237e2906cc6b4a47bfe9ef11d8dcbcbedc3b0a655a14127ad2ff8b4d92e1950`（目录汇总） |
| Konva | 10.14.0 | `konva.min.js` | `e5d23c1d944b30795d309ef557691f7f6d35391946610154193c1ab994f6f49b` |

## 来源

- PDF.js 官方仓库发行页：<https://github.com/mozilla/pdf.js/releases/tag/v6.5.438>
- PDF.js npm 官方包：<https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-6.5.438.tgz>
- Konva 官方仓库发行页：<https://github.com/konvajs/konva/releases/tag/v10.14.0>
- Konva npm 官方包：<https://registry.npmjs.org/konva/-/konva-10.14.0.tgz>

PDF.js 官方 npm tarball 下载日期：2026-12-25；Konva 下载日期：2026-12-24。上述 JavaScript 文件与 `pdfjs/cmaps/`、`pdfjs/wasm/`、`pdfjs/standard_fonts/` 均从对应官方 npm tarball 原样提取，未做压缩、改写或拼接。

PDF.js tarball SHA-256：`7461aefcd27c4ef0dd76f9ca5760f09466eb6b3f934432670c12132e7b3d6faa`。

`pdfjs/cmaps/` 汇总 SHA-256：`f79f55e2765bb9656f9abeec040dc1989f24257396f9eef5b127e08117604ed3`。汇总范围为该目录下 169 个文件；相对路径使用 `/`，按字典序排序后，依次对 `path + NUL + bytes` 做 SHA-256。

`pdfjs/wasm/` 汇总 SHA-256：`9bdfc669e048767e58cdfac4c614c6f989af01206753c0c304663c0ba5b4c0d0`。汇总范围为该目录下 15 个文件（含 JBIG2、OpenJPEG、QCMS、QuickJS 资源与许可证）。

`pdfjs/standard_fonts/` 汇总 SHA-256：`b237e2906cc6b4a47bfe9ef11d8dcbcbedc3b0a655a14127ad2ff8b4d92e1950`。汇总范围为该目录下 16 个文件（14 个 Foxit/Liberation 字体及 2 个许可证）。

## 许可证

- PDF.js：Apache-2.0，完整文本见 `pdfjs/LICENSE`；`pdfjs/wasm/` 与 `pdfjs/standard_fonts/` 内附各组件的许可证文本。
- Konva：MIT，完整文本见 `KONVA-LICENSE`。
