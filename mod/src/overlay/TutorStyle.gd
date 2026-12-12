extends RefCounted
## TutorStyle: the overlay's visual grammar, in one place.
##
## Contract section 3 requirements encoded here:
##
## * rank 1 = solid ring + filled arrow, rank 2 = dashed ring, rank 3 = thin ring.
## * Opacity scales with `prob`, clamped to 0.35 - 1.0.
## * Colour must stay readable on both light and dark tiles and must not rely on
##   red/green alone.
##
## The readability rule is met structurally, not by hoping:
##
## 1. Rank hue is a distinct, high-luminance colour (cyan / amber / violet). Their
##    relative luminance is > 0.4, so they stay legible against dark tiles.
## 2. Every stroke is drawn twice: a near-black halo of width + 2 first, then the
##    rank colour. On light tiles the halo provides the contrast; on dark tiles
##    the bright stroke does. This is the same trick the game's own
##    FloatingHud labels use (dark outline under light text).
## 3. Rank is additionally encoded as SHAPE (solid / dashed / thin) and as a
##    numeral badge, so a player who cannot separate the hues still reads the
##    order. The active path uses the champion's accent instead of the rank hue.
##
## Luminance is computed with the sRGB coefficients from WCAG 2.x so the claim in
## the comment above is checkable by the smoke test rather than asserted.

const MIN_ALPHA := 0.35
const MAX_ALPHA := 1.0

## Rank colours. Cyan, amber, violet: three hues that survive protanopia and
## deuteranopia because they differ mostly in blue-yellow, not red-green. Each is
## also checked for WCAG relative luminance > 0.4 by the smoke test, which is what
## makes "readable on dark tiles" a measured property rather than an opinion.
## The violet is deliberately pale (#c9a0ff, L=0.45): the deeper #b98bff measures
## L=0.36 and would have been the one rank that lost contrast on dark ground.
const RANK_COLORS: Array[Color] = [
	Color("4fd8ff"), # rank 1  -- bright cyan
	Color("ffc247"), # rank 2  -- amber
	Color("c9a0ff"), # rank 3  -- pale violet
]

const HALO_COLOR := Color(0.0, 0.0, 0.0, 0.62)
const TEXT_COLOR := Color("f2f6ff")
const TEXT_SHADOW := Color(0.0, 0.0, 0.0, 0.85)
const STRIP_BACKGROUND := Color(0.043, 0.055, 0.078, 0.73)
const STRIP_BORDER := Color(0.42, 0.47, 0.56, 0.55)

const RING_WIDTH := 2.4
const RING_WIDTH_THIN := 1.2
const HALO_EXTRA := 2.0
const UNIT_RING_RADIUS := 13.0
const TILE_RING_RADIUS := 15.0
const CARD_RING_RADIUS := 17.0
const ARROW_HEAD := 7.0
const ARROW_SHAFT := 2.6
const DASH_LENGTH := 4.0
const DASH_GAP := 3.0

## Bright versions of the default outfit colours, keyed by job, not party order.
const HERO_COLORS := {
	"ACOLYTE_JOB": Color("ff6677"), "TEMPLAR_JOB": Color("ff97bb"),
	"BASTION_JOB": Color("ffba45"), "BOMBARD_JOB": Color("ff8844"),
	"TYRANT_JOB": Color("b28aff"), "BUTCHER_JOB": Color("ca83ff"),
	"DRUID_JOB": Color("9ee566"), "GLADIATOR_JOB": Color("ffad49"),
	"HUNTER_JOB": Color("5bc4ff"), "ORACLE_JOB": Color("92dcff"),
	"SORCERER_JOB": Color("55e2dc"), "ARCHITECT_JOB": Color("51d9ef"),
}

## Circled digits used by the inline label, and the plain digits to use when the
## resolved font cannot draw them. ①②③ are U+2460..U+2462.
const CIRCLED_DIGITS: Array[int] = [0x2460, 0x2461, 0x2462]


static func rank_color(rank: int) -> Color:
	var index: int = clampi(rank - 1, 0, RANK_COLORS.size() - 1)
	return RANK_COLORS[index]


## Contract: "Opacity scales with prob (clamped 0.35-1.0)". A probability of 0
## still gets MIN_ALPHA so the player can see that a suggestion exists; the rank
## order is what conveys the magnitude.
static func alpha_for_prob(prob: float) -> float:
	return clampf(prob, MIN_ALPHA, MAX_ALPHA)


static func color_for(rank: int, prob: float) -> Color:
	var base: Color = rank_color(rank)
	base.a = alpha_for_prob(prob)
	return base


## WCAG 2.x relative luminance of an sRGB colour, ignoring alpha.
static func relative_luminance(color: Color) -> float:
	var linear := func(channel: float) -> float:
		return channel / 12.92 if channel <= 0.04045 else pow((channel + 0.055) / 1.055, 2.4)
	return 0.2126 * linear.call(color.r) + 0.7152 * linear.call(color.g) + 0.0722 * linear.call(color.b)


## WCAG contrast ratio between two opaque colours, 1.0 .. 21.0.
static func contrast_ratio(a: Color, b: Color) -> float:
	var la: float = relative_luminance(a)
	var lb: float = relative_luminance(b)
	var lighter: float = maxf(la, lb)
	var darker: float = minf(la, lb)
	return (lighter + 0.05) / (darker + 0.05)


## True when `font` can draw the circled digit for `rank`, so the overlay only
## uses ①②③ when the active font actually has them. The game's Latin fonts
## (ari-w9500) do not; its CJK fonts (ChillDuanHeiSong) do.
static func supports_badge(font: Font, rank: int) -> bool:
	if font == null:
		return false
	var index: int = clampi(rank - 1, 0, CIRCLED_DIGITS.size() - 1)
	return font.has_char(CIRCLED_DIGITS[index])


## Return the badge character for `rank`, preferring the circled form and falling
## back to the plain numeral. Never returns an empty string, so a missing glyph
## can never collapse the inline label.
static func badge_text(font: Font, rank: int) -> String:
	var index: int = clampi(rank - 1, 0, CIRCLED_DIGITS.size() - 1)
	if supports_badge(font, rank):
		return String.chr(CIRCLED_DIGITS[index])
	return str(index + 1)
