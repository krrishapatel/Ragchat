"""Build examples/garden-handbook.pdf, the sample document for the demo and eval.

The handbook is for a made-up community garden and the text is original to this
repo, so the PDF can be committed and shared freely. Each page covers one topic,
which is what lets the citation eval say which page an answer should cite.

Needs reportlab, which is only used here:

    pip install -e ".[examples]"
    python examples/make_sample_pdf.py
"""

from pathlib import Path

from reportlab import rl_config
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).with_name("garden-handbook.pdf")

# No timestamps or random ids in the file, so rebuilding it gives the same bytes.
rl_config.invariant = 1

PAGES = [
    (
        "Welcome to Ridgeway Community Garden",
        [
            "Ridgeway Community Garden sits on a half acre lot behind the old "
            "library on Ferris Street. It was started by eleven neighbours in a "
            "single spring and now has forty two raised beds, a tool shed, three "
            "compost bays and a small orchard of six apple trees along the north "
            "fence.",
            "Plots are assigned once a year at the March members meeting. New "
            "members join a waiting list and are offered a bed in the order they "
            "signed up. A standard bed is four feet by eight feet. Members who "
            "use a wheelchair or cannot kneel may ask for one of the four raised "
            "tables near the gate, which stand at waist height.",
            "Every member agrees to keep their bed planted and weeded from May to "
            "September. A bed left untended for three weeks gets a friendly note, "
            "and after six weeks it is offered to the next person on the waiting "
            "list.",
        ],
    ),
    (
        "Watering",
        [
            "The garden draws from one city water line with four spigots and two "
            "rain barrels under the shed gutter. Water is metered and the bill is "
            "shared by all members, so please turn spigots off fully and coil "
            "hoses after use.",
            "Water early in the morning or after six in the evening. Midday "
            "watering loses much of the water to evaporation and can scorch "
            "leaves. Soak the soil at the base of each plant instead of spraying "
            "the foliage, which invites mildew.",
            "During a city drought order, hoses are locked and members water only "
            "from the rain barrels with cans. A thick layer of straw mulch keeps "
            "beds moist for two or three extra days, and the garden keeps a "
            "supply of straw bales in the shed for this purpose.",
        ],
    ),
    (
        "Composting",
        [
            "The three compost bays sit behind the orchard. Bay one takes fresh "
            "material, bay two is turned and cooking, and bay three holds "
            "finished compost that any member may take for their bed.",
            "Add vegetable scraps, spent plants, coffee grounds, eggshells and "
            "shredded leaves. Do not add meat, dairy, oily food, pet waste, or "
            "any plant that showed signs of disease, because the pile does not "
            "always get hot enough to kill blight spores.",
            "Aim for roughly two parts brown material, such as dry leaves or "
            "straw, to one part green material, such as kitchen scraps. A pile "
            "that smells sour needs more browns and turning. A pile that stays "
            "cold and dry needs a bucket of water and more greens. The compost "
            "crew turns bay two every second Saturday.",
        ],
    ),
    (
        "The Tool Shed and Safety",
        [
            "Shared tools live in the shed, which opens with a four digit "
            "combination lock. The code changes every January and is emailed to "
            "members only. Never share it with visitors.",
            "Clean soil off tools before hanging them back on the pegboard, and "
            "wipe metal blades with the oily rag in the coffee can so they do not "
            "rust. Report a broken handle or a dull blade on the clipboard by the "
            "door rather than putting it back.",
            "Wear closed shoes in the garden. The first aid kit is on the shelf "
            "above the potting bench and is restocked each month. Children under "
            "twelve may visit with an adult but should not use the long handled "
            "tools or the wheelbarrows unsupervised.",
        ],
    ),
    (
        "Pests Without Poison",
        [
            "Ridgeway is an organic garden. Synthetic pesticides and herbicides "
            "are not allowed anywhere on the lot, including on paths and fences.",
            "Hand pick slugs and snails in the evening, and set shallow saucers "
            "of beer as traps between lettuce rows. Aphids can usually be knocked "
            "off with a firm spray of water from a hose, and the ladybirds in the "
            "orchard will deal with most of what is left.",
            "Cover young brassicas with fine netting to keep cabbage white "
            "butterflies from laying eggs. Plant marigolds and nasturtiums along "
            "bed edges to draw pests away from crops. If a problem spreads across "
            "several beds, raise it with the pest coordinator before trying "
            "anything new.",
        ],
    ),
    (
        "Sharing the Harvest",
        [
            "Each member keeps what grows in their own bed. The orchard apples, "
            "the herb spiral and the two shared rhubarb crowns belong to everyone, "
            "and members may pick a reasonable amount for their household.",
            "On Thursday afternoons from July to October, a cooler by the gate "
            "collects surplus produce for the Ferris Street food pantry. A "
            "volunteer drives it over before five. Please donate only produce "
            "you would eat yourself, washed and free of soft spots.",
            "In the last week of September the garden holds a harvest supper. "
            "Members bring a dish made from something they grew, and the "
            "remaining apples are pressed into cider.",
        ],
    ),
    (
        "Membership, Fees and Winter",
        [
            "Membership costs thirty dollars a year per bed and covers water, "
            "seed starting supplies and insurance. Members who cannot pay may "
            "instead give eight volunteer hours over the season. Fees are due at "
            "the March meeting.",
            "Every member also commits to two work days a year, one in April to "
            "build up beds and one in November to put the garden to bed. At the "
            "November work day the spigots are shut off and drained so the pipes "
            "do not freeze, and the rain barrels are emptied and turned over.",
            "Over winter members are encouraged to sow a cover crop such as "
            "winter rye or crimson clover in their beds. It holds the soil "
            "against erosion and adds nitrogen when it is turned in during "
            "spring.",
        ],
    ),
]


def build(path: Path = OUT) -> Path:
    styles = getSampleStyleSheet()
    story = []
    for number, (title, paragraphs) in enumerate(PAGES):
        if number:
            story.append(PageBreak())
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(Spacer(1, 12))
        for text in paragraphs:
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 8))
    SimpleDocTemplate(
        str(path), pagesize=letter, title="Ridgeway Community Garden Handbook"
    ).build(story)
    return path


if __name__ == "__main__":
    print(f"wrote {build()}")
