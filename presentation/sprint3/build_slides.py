"""Sprint 3 demo: what is new since the 29 October pitch. Same look as the pitch.

    py -3 presentation/sprint3/build_slides.py
    powershell -ExecutionPolicy Bypass -File presentation/sprint2/print/add_animations.ps1 ^
        -Deck "Stone Visualizer - Sprint 3 Demo.pptx" -Pdf "Stone Visualizer - Sprint 3 Demo.pdf" -Skip 0

The two house photos on slides 5 and 6 are openly licensed; their credits are on
the slides, as CC BY and CC BY-SA require.
"""
import os
import sys

from pptx import Presentation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sprint2", "print"))
from build_pitch_pptx import (CARD_D, CARD_L, CARD_LINE, DIM, INK, LIGHT, MUTED_D, MUTED_L, ORANGE, PAPER, TRACK,  # noqa: E402
                              ACCENT_L, eyebrow, new_slide, notes, pill, rect, scrim, text)
from build_pptx import IMAGES, add_picture, apply_theme, emu, set_transition  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Stone Visualizer - Sprint 3 Demo.pptx")
IMG = os.path.join(HERE, "images")


def pic(slide, path, x, y, w, h, alt, radius=0):
    return add_picture(slide, path, x, y, w, h, radius, alt, "Picture: " + os.path.basename(path))


def cover(prs):
    s = new_slide(prs, INK)
    pic(s, os.path.join(IMAGES, "cover.jpg"), 1008, 0, 912, 1080,
        "A brick farmhouse split down the middle: left half as photographed, right half re-clad in stone")
    scrim(s, 1008, 0, 300, 1080)
    eyebrow(s, 128, 330, 840, "SPRINT 3 · WHAT’S NEW", ORANGE)
    text(s, 128, 388, 840, "Stone\nVisualizer", 120, LIGHT, weight=800, lh=1.0, title=True)
    text(s, 128, 660, 800, "From a benchmark to an app that finds the wall.", 44, MUTED_D, lh=1.2)
    text(s, 128, 880, 800, "Vladi Georgiev", 26, DIM)
    notes(s, "Last time I showed that no ready-made model can find a wall, so I have to train one. Since then I "
             "chose the model, trained it, and put it in the app: you add a photo of your house and it finds the wall.")


def recap(prs):
    s = new_slide(prs, PAPER)
    eyebrow(s, 128, 250, 760, "LAST TIME", ACCENT_L)
    text(s, 128, 300, 760, "No ready-made model can find a wall.", 72, INK, weight=800, lh=1.05, title=True)
    text(s, 128, 560, 760, "SAM 2 took the whole building, roof and windows included. So I have to "
                           "fine-tune a model on my own photos.", 32, MUTED_L, lh=1.35)
    pic(s, os.path.join(IMAGES, "seg-wall-sam.jpg"), 968, 308, 824, 464,
        "SAM 2's mask on the old rectory: the whole building in green, roof and windows included", radius=16)
    text(s, 968, 792, 824, "SAM 2 on the old rectory · overlap 0.40 of 1.0", 24, MUTED_L)
    notes(s, "Quick recap. SAM 2 finds paths from one click, but on walls it grabs the whole building, roof and "
             "windows included. The open question was: which model do I train?")


def model(prs):
    s = new_slide(prs, INK)
    eyebrow(s, 128, 128, 1664, "WHICH MODEL?", ORANGE)
    text(s, 128, 184, 1664, "Four models, one result.", 80, LIGHT, weight=800, lh=1.05, title=True)
    text(s, 128, 300, 1600, "Untrained, all four score the same on my houses. So memory decides.", 36, MUTED_D)
    for x, value, colour, label in [(128, "1.3 GB", ORANGE, "SegFormer-B1 · chosen"),
                                    (992, "4.0 GB", LIGHT, "Mask2Former · too big for my 4 GB GPU")]:
        rect(s, x, 420, 800, 380, CARD_D, radius=20, name="Card")
        text(s, x + 48, 468, 704, value, 180, colour, weight=800, lh=1.0)
        text(s, x + 48, 690, 704, label, 36, MUTED_D, lh=1.25)
    text(s, 128, 860, 1664, "Memory for one training step. On the GPU it used 1.1 GB, as predicted.", 26, DIM)
    notes(s, "I tested four models on my own houses. Without training they all scored the same, and none could tell "
             "a window from a wall. So size buys nothing, and memory decides. Mask2Former needs 4 GB to train, and my "
             "laptop GPU has exactly 4 GB. SegFormer-B1 needs 1.3 GB; on the real GPU it used 1.1.")


def trained(prs):
    s = new_slide(prs, INK)
    eyebrow(s, 128, 128, 1664, "FIRST REAL TRAINING RUN", ORANGE)
    text(s, 128, 184, 1664, "Trained on 606 real facades.", 80, LIGHT, weight=800, lh=1.05, title=True)
    text(s, 128, 300, 1600, "A public, hand-labelled set: the CMP Facade Database. My father’s archive alone is too small.",
         32, MUTED_D)
    for i, (value, label) in enumerate([("17 min", "of training, on my laptop’s GPU"),
                                        ("57%", "of windows and doors found on my test houses, up from 6%"),
                                        ("0.6 s", "to find the wall in a new photo")]):
        x = 128 + i * 576
        rect(s, x, 420, 512, 360, CARD_D, radius=20, name="Card")
        text(s, x + 40, 460, 432, value, 120, ORANGE if i == 1 else LIGHT, weight=800, lh=1.0)
        text(s, x + 40, 640, 432, label, 32, MUTED_D, lh=1.3)
    text(s, 128, 860, 1664, "CMP Facade Database: Tylecek and Sara, 2013, CC BY-SA. Found share measured the same way "
                            "before and after training.", 24, DIM)
    notes(s, "The company archive is too small, so I trained on a public set of 606 building facades that people "
             "already marked by hand. It trained in 17 minutes on my laptop's graphics card. The number that matters: "
             "before training, the models recognised 6% of windows and doors on my test houses; now 57%. And it finds "
             "the wall in a new photo in 0.6 seconds.")


def app(prs):
    s = new_slide(prs, PAPER)
    eyebrow(s, 128, 200, 560, "NEW · YOUR OWN HOUSE", ACCENT_L)
    text(s, 128, 250, 560, "Add your house. Tap a stone.", 72, INK, weight=800, lh=1.05, title=True)
    text(s, 128, 480, 560, "The model finds the wall, windows and doors left out. The only question: how wide is "
                           "the wall, because the stones are drawn to scale.", 32, MUTED_L, lh=1.35)
    pill(s, 128, 760, "Live demo", INK, ORANGE, size=32, w=260, h=72)
    pic(s, os.path.join(IMG, "photo_011-showcase.png"), 728, 190, 1064, 674,
        "The showcase with an uploaded house: left half the yellow plaster wall as photographed, right half re-clad "
        "in sand stone panels, door and windows untouched", radius=16)
    text(s, 728, 884, 1064, "Photo: “Street house facade @ Lund”, bjaglin, CC BY 2.0, via Flickr", 24, MUTED_L)
    notes(s, "[Switch to the browser, showcase page.] Add your house, pick this photo. It finds the wall in under a "
             "second, with the door and windows left out. Type the width, tap a stone, drag the slider. This is the "
             "customer view: no corners, no settings.")


def roofs(prs):
    s = new_slide(prs, INK)
    eyebrow(s, 128, 250, 592, "HONEST LIMIT", ORANGE)
    text(s, 128, 300, 592, "It doesn’t know roofs yet.", 72, LIGHT, weight=800, lh=1.05, title=True)
    text(s, 128, 500, 592, "The training facades are cropped below the roof, so on a whole house the stone can run "
                           "onto it. A brush fixes it in seconds. Real labels fix it for good.", 32, MUTED_D, lh=1.35)
    pic(s, os.path.join(IMG, "photo_016-compare.png"), 776, 170, 1016, 700,
        "Before and after on a large brick house: the walls are clad, but the stone also covers the roof and chimneys",
        radius=16)
    text(s, 776, 890, 1016, "Photo: Cornwall Road, Sutton, tonymonblat, CC BY-SA 2.0, via Flickr", 24, MUTED_D)
    notes(s, "Honest limit. On this house the walls are right and the windows are left out, but the stone also goes "
             "onto the roof. None of the training photos shows a roof, so the model never learned where a wall ends. "
             "Today the remove brush fixes it; the real fix is the next slide.")


def tool(prs):
    s = new_slide(prs, PAPER)
    eyebrow(s, 128, 250, 560, "THE FIX · LABELLING TOOL", ACCENT_L)
    text(s, 128, 300, 560, "Click. Pick a class. Enter.", 72, INK, weight=800, lh=1.05, title=True)
    text(s, 128, 500, 560, "Mark 50 to 100 real houses, roofs included. SAM 2 outlines each part in 0.2 s, then the "
                           "model retrains in 17 minutes.", 32, MUTED_L, lh=1.35)
    pic(s, os.path.join(IMG, "labeller.png"), 728, 240, 1064, 599,
        "The labelling tool: the garden path outlined in green by SAM 2 after one click", radius=16)
    notes(s, "That's what the labelling tool is for. Click a surface, SAM 2 outlines it, press a number for what it "
             "is, Enter. With 50 to 100 real houses marked, roofs included, I retrain, which takes 17 minutes.")


MILESTONES = [
    ("M1", "Research complete", "The models and methods are chosen", "Nearly done"),
    ("M2", "Dataset labelled", "About 500 photos are marked", "Tools ready"),
    ("M3", "Thin end-to-end slice", "One photo goes in, a preview comes out", "Done"),
    ("M4", "Model integrated", "The model finds the wall in the app", "We are here"),
    ("M5", "Rendering quality", "Perspective, scale and shadows all finished", "Partly"),
    ("M6", "App deployed", "Clients can use it online", "Partly"),
    ("M7", "Validated", "Tested against real finished jobs, report done", "Not started"),
]


def milestones(prs):
    s = new_slide(prs, INK)
    eyebrow(s, 128, 110, 1664, "THE 7 MILESTONES OF THE PLAN", ORANGE)
    text(s, 128, 160, 1664, "Where we are in the project.", 72, LIGHT, weight=800, lh=1.05, title=True)
    for i, (code, name, done_when, state) in enumerate(MILESTONES):
        y, here = 290 + i * 94, state == "We are here"
        rect(s, 128, y, 1664, 80, ORANGE if here else CARD_D, radius=12, name="Row " + code)
        ink = INK if here else LIGHT
        text(s, 160, y + 20, 90, code, 36, ink, weight=800, lh=1.1)
        text(s, 270, y + 22, 470, name, 32, ink, weight=600, lh=1.1)
        text(s, 760, y + 24, 760, done_when, 28, INK if here else MUTED_D, lh=1.1)
        pill(s, 1560, y + 17, state, INK if here or state == "Done" else LIGHT,
             LIGHT if here else (ORANGE if state == "Done" else TRACK), size=24, w=200, h=46)
    notes(s, "M stands for milestone: the seven checkpoints from my project plan, in order. M3, the working proof of "
             "concept, is done. M1 research is nearly done, and for M2 the tools are ready but my own photos still need "
             "labelling. We are at M4: the model now finds the wall in the app, as a first version. M5 and M6 are partly "
             "there from the proof of concept; M7, testing against real finished jobs, comes last.")


def status(prs):
    s = new_slide(prs, PAPER)
    eyebrow(s, 128, 128, 1664, "WHERE IT STANDS", ACCENT_L)
    text(s, 128, 184, 1664, "M4 has a first version.", 80, INK, weight=800, lh=1.05, title=True)
    text(s, 128, 300, 1600, "M1 nearly closed · M2 tools ready · M3 done · M4 first version: the app finds the wall",
         32, MUTED_L)
    for i, label in enumerate(["Photograph the stone sheets", "Label 50–100 houses with roofs",
                               "Try it with my father’s clients"]):
        x = 128 + i * 576
        rect(s, x, 420, 512, 380, CARD_L, radius=20, line=CARD_LINE, name="Card")
        text(s, x + 40, 460, 432, str(i + 1), 120, ACCENT_L, weight=800, lh=1.0)
        text(s, x + 40, 630, 432, label, 40, INK, lh=1.2)
    notes(s, "Where it stands: the first version of automatic detection works. Next, in order: photograph the stone "
             "sheets, because that depends on the weather; label real houses with roofs and retrain; then put it in "
             "front of real clients of my father's company.")


def questions(prs):
    s = new_slide(prs, INK)
    text(s, 128, 330, 1664, "Questions?", 160, LIGHT, weight=800, lh=1.0, align="center", title=True)
    text(s, 128, 580, 1664, "Would you trust this preview enough to choose a stone?", 44, MUTED_D, align="center")
    notes(s, "Ask for feedback: would they trust this preview enough to choose a stone? What would make it more "
             "convincing?")


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = emu(1920), emu(1080)
    apply_theme(prs)
    prs.core_properties.title = "Stone Visualizer — Sprint 3 demo"
    prs.core_properties.author = "Vladi Georgiev"
    for make in (cover, recap, model, trained, app, roofs, tool, milestones, status, questions):
        make(prs)
    for slide in prs.slides:
        set_transition(slide, "fade")
    prs.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
