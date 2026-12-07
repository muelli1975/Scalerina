"""Bilingual descriptions keyed by model identity, shared with RestoRenate."""
import tkinter as tk

from workflows import LANCZOS
from video_diffusion_config import RECAVSR, SEEDVR2, SEEDVR2_Q4

# Keep descriptions for shared models identical in both portable apps.
DESCRIPTIONS = {
    LANCZOS: (
        "Klassische Skalierung auf die gewählte Ausgabegröße.",
        "Traditional scaling to the selected output size."),
    "remaster_drunet": (
        "Leichtes 1×-Modell gegen Kompressionsblöcke, Farbstufen in Verläufen und Störungen an Kanten. Verarbeitet jedes Bild einzeln.",
        "Lightweight 1× model for blocking, banding and compression noise around edges. Processes each frame individually."),
    "rgb_max_denoise": (
        "1×-Modell gegen Rauschen in Zeichentrick, besonders bei 720p und 1080p. Verarbeitet jedes Bild einzeln. Sehr feine Details können geglättet werden.",
        "1× denoiser for cartoons, especially at 720p and 1080p. Processes each frame individually and may smooth very fine details."),
    "fastvr": (
        "Video-Restaurierung mit zeitlichem Kontext. Wählt den speichersparenden Modus bei weniger als 24 GB Grafikspeicher automatisch. Beim ersten Export werden CUDA-Laufzeit und rund 10,5 GB Gewichte geladen.",
        "Temporal video restoration with low-memory mode selected automatically below 24 GB of VRAM. The first export downloads the CUDA runtime and about 10.5 GB of model weights."),
    SEEDVR2: (
        "Experimentelle generative Videorestaurierung mit zeitlichem Kontext und 8-Bit-Gewichten (Q8_0). Benötigt eine BF16-fähige NVIDIA-GPU. Rund 4,2 GB Modellgewichte werden beim ersten Einsatz geladen. Zunächst einen kurzen Ausschnitt testen.",
        "Experimental temporal video restoration with 8-bit Q8_0 weights. Requires a BF16-capable NVIDIA GPU. Downloads about 4.2 GB of model weights on first use. Start with a short clip."),
    SEEDVR2_Q4: (
        "Experimentelle 4-Bit-Variante (Q4_K_M) für den Vergleich mit Q8_0. Benötigt weniger Gewichtsspeicher; Qualität und Geschwindigkeit bitte vergleichen. Rund 2,5 GB Modellgewichte einschließlich gemeinsamem VAE.",
        "Experimental 4-bit variant (Q4_K_M) for comparison with Q8_0. Uses less weight memory; compare quality and speed. About 2.5 GB of model weights including the shared VAE."),
    RECAVSR: (
        "Für weitgehend saubere Videos. Bei starkem Rauschen oder Kompressionsblöcken können störende Muster entstehen. Benötigt eine NVIDIA-GPU ab der RTX-30-Serie. Beim ersten Einsatz lädt Scalerina die Laufzeit und rund 6,5 GB Modellgewichte.",
        "For fairly clean footage. Heavy noise or compression blocks can produce distracting patterns. Requires an NVIDIA RTX 30-series GPU or newer. Scalerina downloads the runtime and about 6.5 GB of weights on first use."),
    # https://github.com/OpenImagingLab/FlashVSR_Plus
    "flashvsr_turbo": (
        "Experimentelles Videomodell mit zeitlichem Kontext. Benötigt eine NVIDIA-GPU. Beim ersten Export lädt Scalerina die CUDA-Laufzeit und rund 7 GB Modellgewichte.",
        "Experimental video model that uses temporal context. Requires an NVIDIA GPU. Scalerina downloads the CUDA runtime and about 7 GB of model weights on first export."),
    # https://openmodeldb.info/models/2x-LiveActionV1-SPAN
    "liveaction": (
        "Für Realfilm und Digitalvideo mit Kompressionsartefakten, Skalierungsunschärfe oder hellen Säumen an Kanten. Erhält Filmkorn. Bei starkem Korn lassen sich feine Details nur begrenzt zurückgewinnen.",
        "For live-action film and digital video with compression artifacts, resizing blur or edge halos. Preserves grain. Heavy grain can obscure fine detail."),
    # https://openmodeldb.info/models/4x-ClearRealityV1
    "clearreality": (
        "Für relativ klare Aufnahmen mit wenig Korn, besonders Gesichter, Haare und Naturmotive. Ziel ist ein weiches, natürliches Ergebnis. Bei geringer Schärfentiefe oder Bokeh können Artefakte entstehen.",
        "For fairly clear shots with little grain, especially faces, hair and nature scenes. Aims for a soft, natural look. Shallow depth of field or bokeh can produce artifacts."),
    # https://openmodeldb.info/models/4x-PurePhoto-span
    "purephoto": (
        "Für Amateur- und Profifotos, besonders für Haare und Tierfell. Auch kleine Fotos können gelingen. Als Richtwert nennt der Autor je nach Motiv etwa 300 Pixel an der kürzeren Seite.",
        "For amateur and professional photos, especially hair and fur. Small photos can also work. The author suggests roughly 300 pixels on the shorter side, depending on the subject."),
    # https://openmodeldb.info/models/4x-SPANkendata
    "spankendata": (
        "4×-Modell für saubere, niedrig aufgelöste Vorlagen. Der Autor hat es als Ausgangsmodell für weiteres Training entwickelt.",
        "4× model for clean, low-resolution sources. The author developed it as a starting point for further training."),
    # https://openmodeldb.info/models/4x-Nomos8k-span-otf-medium
    "nomos": (
        "Vor allem für Fotos mit Qualitätsverlusten. Medium ist die mittlere der drei Varianten und korrigiert zurückhaltender als Strong.",
        "Primarily for degraded photos. Medium is the middle of three variants and applies a gentler correction than Strong."),
    # https://openmodeldb.info/models/4x-Nomos8k-span-otf-strong
    "nomos_strong": (
        "Vor allem für Fotos mit stärkeren Qualitätsverlusten. Strong wurde auf die ausgeprägtesten Bildstörungen der drei Varianten trainiert.",
        "Primarily for more heavily degraded photos. Of the three variants, Strong was trained with the most severe degradations."),
    # https://huggingface.co/Phips/PULSE
    "pulse_fast": (
        "Leichtes 2×-Modell für saubere oder leicht weiche Aufnahmen. Für kurze Rechenzeiten auf der CPU ausgelegt.",
        "Lightweight 2× model for clean or slightly soft footage. Designed for fast processing on the CPU."),
    # https://huggingface.co/Phips/NERVE
    "nerve": (
        "Für unscharfe, verrauschte und komprimierte Aufnahmen. Rekonstruiert plausible Texturen pro Einzelbild.",
        "For blurry, noisy and compressed footage. Reconstructs plausible textures per frame."),
    # https://openmodeldb.info/models/4x-NomosUni-span-multijpg
    "nomos_multijpg": (
        "Schneller 4×-Allrounder für JPEG-komprimiertes und bereits skaliertes Bildmaterial. Trainiert mit JPEG-Qualitäten bis hinunter zu 40 und mehreren Verfahren zum Verkleinern und Vergrößern.",
        "Fast general-purpose 4× upscaler for JPEG-compressed and previously resized images. Trained with JPEG quality down to 40 and several downsampling and upsampling methods."),
    # https://openmodeldb.info/models/2x-NomosUni-span-multijpg-ldl
    "nomos_multijpg_ldl": (
        "Schnelles 2×-Modell für JPEG-komprimierte oder bereits skalierte Aufnahmen. Die LDL-Variante soll unscharfe Bildbereiche und Schärfentiefe besser erhalten.",
        "Fast 2× model for JPEG-compressed or previously resized footage. The LDL variant aims to better preserve out-of-focus areas and depth of field."),
    # https://github.com/Sirosky/Upscale-Hub/releases/tag/AniSD
    "anisd": (
        "Für digital produzierte SD-Anime von DVD oder aus dem Web. Diese SPAN-Variante empfiehlt der Autor als Allrounder. Sie soll typische Störungen mindern und die Zeichnung ohne Überschärfung erhalten.",
        "For digital SD anime from DVD or the web. The author recommends this SPAN variant for general use. It aims to reduce common defects while preserving the original drawing without oversharpening."),
    # https://openmodeldb.info/models/2x-NomosUni-compact-otf-medium
    "nomos_uni": (
        "Schneller 2×-Allrounder für mäßige JPEG-Kompression, leichtes Rauschen und etwas Unschärfe.",
        "Fast general-purpose 2× upscaler for moderate JPEG compression, mild noise and slight blur."),
    # https://openmodeldb.info/models/4x-LSDIRCompactC3
    "lsdir_c3": (
        "Vergrößert JPEG-komprimierte Fotos um 4×. Der Autor nennt JPEG-Qualitätswerte von 30 bis 100.",
        "Enlarges JPEG-compressed photos by 4×. The author gives a JPEG quality range of 30 to 100."),
    # https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.3.0
    "real_general": (
        "Sehr kleines 4×-Modell für allgemeine Motive. Entrauscht stärker als WDN. Die kleine Modellgröße begrenzt die Restaurierungsleistung.",
        "Very small 4× model for general scenes. Applies stronger denoising than WDN. Its small size limits restoration capacity."),
    # https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.3.0
    "real_wdn": (
        "Sehr kleines 4×-Modell für allgemeine Motive. WDN entrauscht nur schwach und lässt mehr vom ursprünglichen Rauschen stehen.",
        "Very small 4× model for general scenes. WDN uses weak denoising and retains more of the original noise."),
    # https://github.com/Sirosky/Upscale-Hub/releases/tag/OpenProteus
    "openproteus": (
        "Für hochwertige, rauscharme Realaufnahmen aus Film und Fernsehen in HD oder Full HD. Ziel ist eine originalgetreue Vergrößerung in Richtung 4K, ohne Kanten zu überschärfen.",
        "For high-quality, low-noise HD or Full HD live-action film and TV. Designed for faithful enlargement toward 4K while avoiding oversharpened edges."),
    # https://openmodeldb.info/models/4x-Nomos2-hq-mosr
    "Nomos2 HQ MoSR 4×": (
        "Für saubere Fotos, trainiert auf Vorlagen ohne künstliche Qualitätsverluste. Bei sichtbaren JPEG-Artefakten empfiehlt der Autor, sie vor dem Vergrößern zu reduzieren.",
        "For clean photos, trained on inputs without added degradation. For visible JPEG artifacts, the author recommends reducing them before enlargement."),
    # https://openmodeldb.info/models/4x-Nomos2-hq-dat2
    "Nomos2 HQ DAT2 4×": (
        "Wie die MoSR-Variante für saubere Fotos entwickelt und trainiert. Diese Variante verwendet DAT2 zur vierfachen Vergrößerung.",
        "Like the MoSR variant, this model was developed and trained for clean photos. It uses DAT2 for 4× enlargement."),
    # https://openmodeldb.info/models/4x-FaceUpDAT
    "4× FaceUpDAT": (
        "Spezialisiert auf Gesichter in Fotos guter Ausgangsqualität. Auf dem FaceUp-Datensatz trainiert.",
        "Specializes in faces in good-quality photos. Trained on the FaceUp dataset."),
    # https://huggingface.co/ByteDance-Seed/SeedVR2-3B
    "SeedVR2 3B INT8": (
        "Generatives Modell zur Restaurierung von Bildern und Videos in einem Diffusionsschritt. Hier kommt die quantisierte 3B-Variante zum Einsatz.",
        "Generative model for restoring images and video in a single diffusion step. This app uses the quantized 3B variant."),
    # https://github.com/cswry/VOSR
    "VOSR 2.0": (
        "Generatives Modell für Einzelbilder. Rekonstruiert feine Strukturen in einem Schritt allein aus der Bildvorlage.",
        "Generative model for still images. Reconstructs fine structures in one step using the image alone."),
    # https://openmodeldb.info/models/4x-Nomos8kDAT
    "Nomos8kDAT 4×": (
        "Für die vierfache Vergrößerung von Fotos. Beim Training wurden JPEG-Kompression, Unschärfe und Größenänderungen kombiniert.",
        "For 4× photo enlargement. Training combined JPEG compression, blur and resizing."),
    # https://openmodeldb.info/models/4x-RealWebPhoto-v4-dat2
    "RealWebPhoto v4": (
        "Für Webfotos, auch nach mehrfachem Verkleinern und erneuter JPEG- oder WebP-Kompression. Berücksichtigt außerdem Rauschen und optische Unschärfe.",
        "For web photos, including repeated resizing and JPEG or WebP recompression. Also addresses noise and lens blur."),
    # https://github.com/xinntao/Real-ESRGAN
    "Real-ESRGAN": (
        "Allrounder für die Restaurierung und Vergrößerung realer Aufnahmen. Auf synthetisch erzeugten Bildstörungen trainiert, darunter Unschärfe, Rauschen und Kompression.",
        "General-purpose restoration and enlargement for real-world imagery. Trained with synthetic degradation, including blur, noise and compression."),
    # https://openmodeldb.info/models/4x-NMKD-Siax-CX
    "NMKD Siax 4×": (
        "Allrounder für saubere oder leicht komprimierte Vorlagen. Für JPEG nennt der Autor eine Qualitätseinstellung ab etwa 75.",
        "General-purpose upscaler for clean or lightly compressed inputs. For JPEG, the author suggests a quality setting of about 75 or higher."),
    # https://openmodeldb.info/models/4x-Remacri
    "Remacri 4×": (
        "Kombiniert mehrere Modelle, darunter Siax und Superscale. Ziel sind mehr Details und weniger Glättung, besonders bei Hautstrukturen.",
        "Blends several models, including Siax and Superscale. Aims for more detail and less smoothing, particularly on skin."),
    # https://openmodeldb.info/models/4x-UltraSharp
    "UltraSharp 4×": (
        "Erzeugt ausgeprägte Details und Texturen. Hauptsächlich auf JPEG-Kompression trainiert, auch für stark komprimierte Vorlagen geeignet.",
        "Produces pronounced detail and texture. Trained mainly on JPEG compression and can also handle heavily compressed inputs."),
    # https://openmodeldb.info/models/4x-UltraSharpV2
    "UltraSharp V2": (
        "Für realistische Motive, Anime, Cartoons, Illustrationen und Kunstwerke. Die Vollversion verwendet DAT2.",
        "For realistic imagery, anime, cartoons, illustrations and artwork. The full model uses DAT2."),
    # https://openmodeldb.info/models/4x-UltraSharpV2
    "UltraSharp V2 Lite": (
        "Lite-Variante der V2-Reihe für realistische Motive, Anime, Cartoons und Illustrationen. Verwendet die kompaktere RealPLKSR-Architektur.",
        "Lite variant of the V2 family for realistic imagery, anime, cartoons and illustrations. Uses the smaller RealPLKSR architecture."),
    # https://github.com/JingyunLiang/SwinIR
    "SwinIR-S 4×": (
        "Leichte SwinIR-Variante für klassische 4×-Vergrößerung. Auf DIV2K trainiert, für bikubisch verkleinerte Vorlagen.",
        "Lightweight SwinIR variant for classical 4× enlargement. Trained on DIV2K for inputs reduced with bicubic downsampling."),
    # https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md
    "Real-ESRGAN Anime 4×": (
        "Für Anime-Illustrationen optimierte 4×-Variante. Verwendet ein kleineres Netz mit sechs Modellblöcken.",
        "A 4× variant optimized for anime illustrations. Uses a smaller network with six model blocks."),
    # https://openmodeldb.info/models/4x-AnimeSharp
    "AnimeSharp 4×": (
        "Für Anime, auch für Schrift einsetzbar. Kombiniert UltraSharp und TextSharp. Laut Autor liegen die Stärken vor allem bei Anime.",
        "For anime, with support for text as well. Blends UltraSharp and TextSharp. The author reports better results on anime than on text."),
    "Lanczos": (
        "Klassische Skalierung ohne KI. Interpoliert vorhandene Bildpunkte und eignet sich auch für schnelle Größenanpassungen.",
        "Traditional scaling without AI. Interpolates existing pixels and is useful for quick resizing."),
}


def position_tooltip(window):
    window.update_idletasks()
    pointer_x, pointer_y = window.winfo_pointerxy()
    left, top = window.winfo_vrootx(), window.winfo_vrooty()
    right = left + window.winfo_vrootwidth()
    bottom = top + window.winfo_vrootheight()
    width, height = window.winfo_reqwidth(), window.winfo_reqheight()
    x, y = pointer_x + 14, pointer_y + 18
    # If Tk only reports the primary display, keep the cursor as the anchor
    # on the other displays rather than clamping to the primary display.
    if left <= pointer_x < right and x + width > right:
        x = max(left, pointer_x - width - 14)
    if top <= pointer_y < bottom and y + height > bottom:
        y = max(top, pointer_y - height - 18)
    window.geometry(f"+{x}+{y}")


class ModelHints:
    """Show a non-focusable hint beside the highlighted row or selected control."""
    def __init__(self, control, selected, language):
        self.control = control
        self.selected = selected
        self.language = language
        self.timer = self.window = self.key = None
        control.bind("<Enter>", lambda e: self.schedule(self.selected()), add="+")
        for event in ("<Leave>", "<ButtonPress>", "<Unmap>", "<Destroy>"):
            control.bind(event, self.hide, add="+")

    def schedule(self, key):
        if key == self.key:
            return
        self.hide()
        if key in DESCRIPTIONS:
            self.key = key
            self.timer = self.control.after(450, self.show)

    def hide(self, *_):
        self.key = None
        if self.timer is not None:
            self.control.after_cancel(self.timer)
            self.timer = None
        if self.window is not None:
            self.window.destroy()
            self.window = None

    def show(self):
        self.timer = None
        control = self.control
        window = self.window = tk.Toplevel(control)
        window.withdraw()
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        text = DESCRIPTIONS[self.key][int(self.language() == "en")]
        tk.Label(window, text=text, fg="#eee9df", bg="#25231f", padx=10, pady=7,
                 wraplength=325, justify="left").pack()
        position_tooltip(window)
        window.deiconify()

    def bind_menu(self, menu):
        def active(_event):
            index = menu.index("active")
            key = menu.entrycget(index, "value") if index is not None and menu.type(index) == "radiobutton" else None
            self.schedule(key)
        menu.bind("<<MenuSelect>>", active, add="+")
        for event in ("<Unmap>", "<Leave>", "<ButtonRelease-1>", "<Escape>"):
            menu.bind(event, self.hide, add="+")
