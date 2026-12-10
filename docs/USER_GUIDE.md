# SwinMSI user guide

This guide is for mass spectrometry imaging (MSI) researchers. **You do not need to know
programming.** SwinMSI reads your MSI dataset, reconstructs each ion image on a 4 times finer
grid (for example from 200 µm to 50 µm pixels), and saves the result as pictures and as a new
imzML dataset.

- [1. What you need](#1-what-you-need)
- [2. Option A: in the web browser](#2-option-a-in-the-web-browser)
- [3. Option B: on your own computer](#3-option-b-on-your-own-computer)
- [4. The results](#4-the-results)
- [5. Is SwinMSI suitable for your tissue?](#5-is-swinmsi-suitable-for-your-tissue)
- [6. Settings](#6-settings)
- [7. If something goes wrong](#7-if-something-goes-wrong)

## 1. What you need

**Your data in imzML format.** An imzML dataset always consists of **two files with the same
name** in the same folder:

```
mydata.imzML
mydata.ibd
```

Most imaging software can export imzML, for example SCiLS Lab (Bruker), HDI (Waters) and
ImageQuest (Thermo Fisher). Profile and centroid spectra, full datasets and peak lists all
work, and peak picking is not needed beforehand. Please export **without compression**.

**The image** should have at least 16 × 16 pixels; 50 × 50 or more is better.

No data at hand? Use the example in the folder `examples/demo` (rat brain, DESI, 200 µm).

## 2. Option A: in the web browser

Nothing is installed on your computer. You need a Google account.

1. Open **[SwinMSI on your own data](https://colab.research.google.com/github/zhihaozhao98/SwinMSI/blob/main/examples/SwinMSI_on_your_own_data.ipynb)**.
2. Run the four steps one after another by clicking the round ▶ button of each step:
   *prepare*, *choose your data*, *run*, *save the results*.
   If a window warns that the notebook is from GitHub, click *Run anyway*.

The page asks Colab for a graphics card (GPU), which makes step 3 faster. If none is free,
SwinMSI runs on the processor (CPU), only more slowly; the example then takes about 3 minutes.
Step 1 shows which one is used. To choose yourself, use the menu *Runtime → Change runtime type*
(*T4 GPU* or *CPU*) before step 1.

Datasets up to about 500 MB can be uploaded directly. For larger ones, copy both files to your
Google Drive first and choose *Google Drive* in step 2.

## 3. Option B: on your own computer

This is the better choice for large or confidential data: your data stay on your computer.
A graphics card is not required.

### Windows

1. **Download SwinMSI:** open
   [this link](https://github.com/zhihaozhao98/SwinMSI/archive/refs/heads/main.zip), then
   right-click the ZIP file and choose *Extract All*.
2. **Run it:** open the extracted folder and **drag your `.imzML` file onto `SwinMSI.bat`**. (Or
   double-click `SwinMSI.bat` and choose the file.) If Windows shows "Windows protected your PC",
   click *More info*, then *Run anyway*.
3. **Only the first time:** answer **Y** when you are asked whether to install *uv*, a free program
   that sets up Python, and wait a few minutes while the packages (about 300 MB) and the trained
   model (160 MB) are downloaded.

The window shows the progress and, at the end, the folder with your results.

### macOS and Linux (or Windows with the command line)

1. Install uv. On macOS and Linux, open the *Terminal* and paste

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   On Windows, open *PowerShell* and paste

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Then close the window and open a new one.
2. [Download SwinMSI](https://github.com/zhihaozhao98/SwinMSI/archive/refs/heads/main.zip),
   extract it, and go to its folder, for example

   ```bash
   cd Downloads/SwinMSI-main
   ```

3. Run SwinMSI on the example, then on your own file:

   ```bash
   uv run swinmsi_sr.py examples/demo/rat_brain_DESI_200um.imzML
   uv run swinmsi_sr.py "/path/to/mydata.imzML"
   ```

   Tip: type `uv run swinmsi_sr.py ` and drag the file into the window; the path is filled in.

The first run downloads the packages and the model; later runs start at once.

## 4. The results

The results are in a new folder next to your data, `mydata_SwinMSI`:

| File | Content |
|---|---|
| `overview.png` | your data and the SwinMSI images side by side, for the main ions |
| `ion_images` | one picture per ion |
| `ions.csv` | the list of the ions with their mean intensities (opens in Excel) |
| `mydata_SwinMSI_x4.imzML` and `.ibd` | the reconstructed images as an imzML dataset |
| `log.txt` | a record of the run |

Pictures show the pixels as they are, without smoothing, and both panels of a picture share one
color scale. Unless you choose the m/z values yourself, SwinMSI takes the 50 main ions: those
with strong, connected images. Ions that are brighter outside the tissue than inside it
(matrix, solvent) come last.

## 5. Is SwinMSI suitable for your tissue?

SwinMSI was trained on brain and kidney sections of rats and mice. It reconstructs structures
that your measurement already contains in coarse form, such as layers, tracts and lesion borders.
It cannot restore structures smaller than your pixels, and these need a measurement at high
resolution. For the size and the mean intensity of large regions, please use your original data.

**Test it with one image.** If you have one image of your tissue at *high* resolution (for example
50 µm), SwinMSI can test itself: it makes a 4 times coarser copy of the image, reconstructs it, and
compares the result with your measurement and with ordinary interpolation.

```bash
uv run swinmsi_sr.py my_highres_data.imzML --check
```

(In the browser, tick *test mode* in step 3.) The comparison is printed at the end and saved in
`overview.png` and `check.csv`. If SwinMSI is clearly better than interpolation, you can use it on
low-resolution images of the same tissue. If not, the model should be retrained on your type of
tissue; see *Train* in the [README](../README.md#2-train).

## 6. Settings

Settings are written after the file name, for example
`uv run swinmsi_sr.py mydata.imzML --top 200`.

| Setting | Meaning |
|---|---|
| `--mz 760.585 834.600` | reconstruct only these m/z values |
| `--mz-file my_ions.csv` | take the m/z values from a text or CSV file (one per line, first column) |
| `--top 200` | reconstruct the 200 main ions (default 50; 0 = all, at most 3000) |
| `--ppm 20` | m/z window of ± 20 ppm (default: estimated from your data) |
| `--out D:\results` | save the results in another folder |
| `--check` | test mode, see section 5 |
| `--no-imzml` | save the pictures only |
| `--z 2` | use section 2 of a file that holds several sections |
| `--device cpu` | do not use the graphics card |

**With an NVIDIA graphics card** (faster for large images): on Linux the card is used
automatically. On Windows, run once `uv sync` in the SwinMSI folder (a download of about 3 GB), and
then start SwinMSI with `uv run python swinmsi_sr.py mydata.imzML`.

## 7. If something goes wrong

| Message or problem | What to do |
|---|---|
| *The file … .ibd is missing* | Put the `.imzML` and the `.ibd` file in the same folder, with the same name. |
| *The file … .ibd is incomplete* | Copying or uploading was interrupted. Copy or upload the file again; for large files in Colab, use Google Drive. |
| *… is not an imzML file* | Export the data as imzML, see section 1. |
| *This imzML file is zlib-compressed* | Export it again with compression switched off. |
| *None of the given m/z values has any signal* | Your data may have a mass offset. Use the m/z values that your imaging software shows for this file, or a wider window, e.g. `--ppm 100`. |
| *The .imzML and .ibd files carry different identifiers* | Usually harmless. If the images look wrong, check that both files come from the same export. |
| *Neighbouring pixels … are hardly related* | The ion images are mostly noise, or the structures are smaller than your pixels. Try other ions with `--mz`. |
| *The trained model could not be downloaded* | Check the internet connection and start SwinMSI again (the download goes on where it stopped), or download the file in the browser as the message says. |
| *There is not enough memory* | Close other programs, or add `--device cpu`. |
| *uv is not recognized* / *command not found* | Close the window and open a new one after installing uv. |
| The pictures show the matrix instead of the tissue | Give the m/z values of your compounds with `--mz`. |
| The pictures are upside down compared with your software | SwinMSI draws the first line at the top, as defined by imzML; some programs draw it at the bottom. The data are the same. |
| Anything else | Please open an [issue](https://github.com/zhihaozhao98/SwinMSI/issues) and attach the file `log.txt` from the results folder. |
