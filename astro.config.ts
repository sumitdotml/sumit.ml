import mdx from "@astrojs/mdx";
import sitemap from "@astrojs/sitemap";
import react from "@astrojs/react";
import { defineConfig } from "astro/config";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import type { Nodes, Root } from "mdast";
import type { Plugin, Transformer } from "unified";

const prettyArrow = "⇒";
const plainArrowPattern = /(^|[^-])->(?!>)/g;

function replaceTextArrows(node: Nodes): void {
	if (node.type === "text" && typeof node.value === "string") {
		node.value = node.value.replace(plainArrowPattern, `$1${prettyArrow}`);
		return;
	}

	if ("children" in node && Array.isArray(node.children)) {
		node.children.forEach(replaceTextArrows);
	}
}

const remarkPrettyArrows: Plugin<[], Root> = () => {
	const transformer: Transformer<Root, Root> = (tree, file) => {
		const filePath = String(file.path ?? file.history?.[0] ?? "");

		if (filePath.includes("/src/content/research/")) {
			return;
		}

		replaceTextArrows(tree);
	};

	return transformer;
};

type HastNode = {
	type: string;
	tagName?: string;
	value?: string;
	properties?: Record<string, unknown>;
	children?: HastNode[];
};

const text = (value: string): HastNode => ({ type: "text", value });
const el = (
	tagName: string,
	className: string[] | null,
	children: HastNode[],
): HastNode => ({
	type: "element",
	tagName,
	properties: className ? { className } : {},
	children,
});

const UNIT = "(?:%|x|×|pp|s|ms|µs|bytes?|tokens?|[KMGT]i?B|[kKMB])";
// one number with an optional sign and unit: "77.8%", "+123.03 ms", "~1 ms"
const QUANTITY = `[~≈]?[+\\-−]?\\d[\\d,]*(?:\\.\\d+)?(?:e[-+−]?\\d+)?\\s?${UNIT}?`;

// keeping 3 compact forms besides a single quantity, because the older pages
// use them as prose: "19/20", "25–40%" and "−3.7 pp [−8.3, +1.3]"
const isQuantity = (value: string): boolean =>
	new RegExp(
		`^${QUANTITY}(?:(?:[/–]${QUANTITY}){1,2}| \\[${QUANTITY}, ${QUANTITY}\\])?$`,
	).test(value);

// accepting cells such as "4,208 / 4,208 (100%)", which still align as numbers
const isNumeric = (value: string): boolean =>
	/\d/.test(value) &&
	/^[\d\s.,%×~≈±+\-−–—/()[\]:→≤≥]+$/.test(
		value
			.replace(new RegExp(`(\\d)\\s?${UNIT}(?![A-Za-z])`, "g"), "$1")
			.replace(/(\d)e[-+−]?(\d)/g, "$1$2"),
	);

// breaking long paths at their separators instead of in the middle of a word
// but never inside a line range such as ":198-201". Code with spaces already
// has places to break
const withBreaks = (value: string): HastNode[] => {
	if (value.includes(" ")) return [text(value)];
	const lines = value.match(/:\d+(?:-\d+)?$/)?.[0] ?? "";
	const path = value.slice(0, value.length - lines.length);
	const parts = path
		.split(/(?<=[/_])(?=[^/_])/)
		.flatMap((part, i) =>
			i ? [el("wbr", null, []), text(part)] : [text(part)],
		);
	return lines ? [...parts, el("span", ["no-break"], [text(lines)])] : parts;
};

// turning number-only code into prose, and keeping the variable of a
// single-letter assignment such as `n = 200` in italic, like the math
function plainNumbers(node: HastNode, limit = 30): void {
	if (!node.children || node.tagName === "pre") return;
	node.children = node.children.map((child, i, siblings) => {
		if (
			child.type === "element" &&
			child.tagName === "code" &&
			child.children?.length === 1 &&
			child.children[0].type === "text"
		) {
			const raw = String(child.children[0].value).replace(/--/g, "–");
			const afterVersion = /\bversion\s*$/i.test(siblings[i - 1]?.value ?? "");
			if (isQuantity(raw) && !afterVersion) {
				return el("span", ["research-number"], [text(raw)]);
			}
			const assignment = raw.match(/^([A-Za-z])\s*=\s*(.+)$/);
			if (assignment && isNumeric(assignment[2])) {
				return el("span", null, [
					el("span", ["research-var"], [text(assignment[1])]),
					text(` = ${assignment[2]}`),
				]);
			}
			// keeping short code on one line: 30 characters fit a phone's list item,
			// 16 fit a table cell
			if (raw.length <= limit) {
				child.properties = {
					...child.properties,
					className:
						raw.length > 20 ? ["code-short", "code-medium"] : ["code-short"],
				};
			} else {
				child.children = withBreaks(String(child.children[0].value));
			}
			return child;
		}
		plainNumbers(child, child.tagName === "table" ? 16 : limit);
		return child;
	});
}

const isBlank = (n: HastNode) =>
	n.type === "text" && String(n.value).trim() === "";

// turning a paragraph that is only *Figure N. ...* or *Table N. ...* (or the
// bold version) into a caption, with the "Figure N." label in bold
function captions(node: HastNode): void {
	if (!node.children) return;
	for (const child of node.children) {
		if (child.type === "element" && child.tagName === "p") {
			const kids = (child.children ?? []).filter((k) => !isBlank(k));
			const only = kids.length === 1 ? kids[0] : null;
			if (
				only?.type === "element" &&
				(only.tagName === "em" || only.tagName === "strong") &&
				only.children?.[0]?.type === "text"
			) {
				const first = String(only.children[0].value);
				const label = first.match(/^(Figure|Table)\s+\d+[.:]/);
				if (label) {
					child.properties = { className: ["research-caption"] };
					child.children =
						only.tagName === "strong"
							? [only]
							: [
									el("strong", null, [text(label[0])]),
									text(first.slice(label[0].length)),
									...only.children.slice(1),
								];
					continue;
				}
			}
		}
		captions(child);
	}
}

// keeping names such as "Chat 2" on one line in headings
function headingNumbers(node: HastNode): void {
	if (!/^h[1-4]$/.test(node.tagName ?? "")) {
		node.children?.forEach(headingNumbers);
		return;
	}
	node.children = node.children?.flatMap((child) =>
		child.type === "text"
			? String(child.value)
					.split(/\b([A-Z][a-z]+ \d+)\b/)
					.map((part, i) =>
						i % 2 ? el("span", ["no-break"], [text(part)]) : text(part),
					)
			: [child],
	);
}

// keeping a typed "->" in one piece
function arrows(node: HastNode): void {
	if (!node.children || node.tagName === "pre") return;
	node.children = node.children.flatMap((child) => {
		arrows(child);
		if (child.type !== "text" || !child.value?.includes("->")) return [child];
		return child.value
			.split(/(-+>)/)
			.map((part, i) =>
				i % 2 ? el("span", ["no-break"], [text(part)]) : text(part),
			);
	});
}

// opening links to other sites in a new tab, and naming column headers for
// screen readers
function setAttributes(node: HastNode): void {
	const href = String(node.properties?.href ?? "");
	if (node.tagName === "a" && /^https?:\/\/(?!sumit\.ml(?:\/|$))/.test(href)) {
		node.properties = { ...node.properties, target: "_blank", rel: "noopener" };
	}
	if (node.tagName === "td" && node.children?.length === 1) {
		const [only] = node.children;
		if (only.tagName === "a") {
			only.properties = { ...only.properties, className: ["cell-link"] };
		}
	}
	if (node.tagName === "thead") {
		for (const cell of elements(node, "tr").flatMap((tr) =>
			elements(tr, "th"),
		)) {
			cell.properties = { ...cell.properties, scope: "col" };
		}
	}
	node.children?.forEach(setAttributes);
}

// letting the keyboard reach a table, figure, code block or equation, but only
// while it scrolls
const scrollFocus = `
for (const frame of document.querySelectorAll(".research-table, .research-figure-canvas, .research-content pre, .research-content .katex-display")) {
	const caption =
		frame.parentElement.querySelector(":scope > figcaption") ??
		(frame.nextElementSibling?.matches(".research-caption") ? frame.nextElementSibling : null);
	const name = frame.matches("pre") ? "Code" : frame.matches(".katex-display") ? "Equation" : caption
		? caption.textContent.replace("Open image", "")
		: "Table: " + [...frame.querySelectorAll("th")].map((th) => th.textContent.trim()).filter(Boolean).join(", ");
	const update = () => {
		const scrolls = frame.scrollWidth > frame.clientWidth + 1;
		for (const [key, value] of [["tabindex", "0"], ["role", "region"], ["aria-label", name.replace(/\\s+/g, " ").trim()]]) {
			if (scrolls) frame.setAttribute(key, value);
			else frame.removeAttribute(key);
		}
	};
	const observer = new ResizeObserver(update);
	observer.observe(frame);
	for (const child of frame.children) observer.observe(child);
	document.fonts.ready.then(update);
}`;

// estimating column widths in em of the table font, padding included
const COLUMN = 660 / 13.5;
const WIDE = 1120 / 13.5;
const PROSE = 80; // characters from which a cell may take many lines
const width = (characters: number) => characters * 0.53 + 1.3;

const visibleText = (node: HastNode): string =>
	String(node.properties?.className ?? "").includes("katex-mathml")
		? ""
		: (node.value ?? (node.children ?? []).map(visibleText).join(""));

// counting characters, with capitals as slightly wider
const lengthOf = (value: string): number =>
	value.length + 0.1 * (value.match(/[A-Z]/g)?.length ?? 0);

// finding the length of the longer line when a text breaks into two, before
// its bracket if both parts are short: "Tight 7.0 GiB, Cache ON" /
// "(65,536 slots)"
const inTwoLines = (value: string): number => {
	const bracket = value.indexOf(" (");
	const breaks =
		bracket > 0 && Math.max(bracket, value.length - bracket - 1) <= 24
			? [{ index: bracket, 0: " " }]
			: [...value.matchAll(/[\s/-]+/g)];
	return Math.min(
		lengthOf(value),
		...breaks.map(({ index, 0: gap }) =>
			Math.max(
				lengthOf(value.slice(0, index) + gap.trim()),
				lengthOf(value.slice(index + gap.length)),
			),
		),
	);
};

// keeping a table in the reading column if its short cells fit there in two
// lines and its prose cells get 24 characters a line, and otherwise making it
// wide. A table of two columns always has the room, with 40 characters for prose
function sizeTable(table: HastNode): boolean {
	const [head, ...body] = elements(table, "thead", "tbody").flatMap((part) =>
		elements(part, "tr").map((row) => elements(row, "th", "td")),
	);
	const columns = head.map((cell, i) => {
		const title = visibleText(cell).trim();
		const cells = body.map((row) => visibleText(row[i]).trim());
		const longest = Math.max(...cells.map(lengthOf));
		const numbers = body[0][i].properties?.align === "right";
		return {
			prose: longest > PROSE,
			whole: Math.max(lengthOf(title), longest),
			one: Math.max(inTwoLines(title), longest),
			two:
				longest > PROSE
					? head.length > 2
						? 24
						: 40
					: Math.max(
							inTwoLines(title),
							...(numbers ? [longest] : cells.map(inTwoLines)),
						),
		};
	});
	const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
	const sizes = columns.map(({ two }) => width(two));
	const least = sum(sizes);
	const wide = columns.length > 2 && least > COLUMN;
	const room = wide ? WIDE : COLUMN;
	if (wide) table.properties = { style: `--min:${least.toFixed(1)}em` };

	// leaving the widths to the browser when every cell fits on one line, or
	// when several columns have to share the room with prose. On a phone the
	// longest column of three still gets half of it
	const prose = columns.some((column) => column.prose);
	if (sum(columns.map(({ whole }) => width(whole))) <= room) return wide;
	if (prose && columns.length > 2) {
		if (columns.length === 3) {
			const longest = Math.max(...columns.map((column) => column.whole));
			table.children?.unshift(
				el(
					"colgroup",
					null,
					columns.map(({ whole }) =>
						el("col", whole === longest ? ["col-long"] : null, []),
					),
				),
			);
		}
		return wide;
	}

	// giving spare room to the columns that need the least to fit on one line
	columns
		.map(({ one }, i) => ({ i, one: width(one), extra: width(one) - sizes[i] }))
		.sort((a, b) => a.extra - b.extra)
		.forEach(({ i, one, extra }) => {
			if (sum(sizes) + extra <= room) sizes[i] = one;
		});
	const cols = columns.map(({ prose }, i) => ({
		...el("col", null, []),
		properties: prose ? {} : { style: `--col:${sizes[i].toFixed(1)}em` },
	}));
	table.children?.unshift(el("colgroup", null, cols));
	return wide;
}

// giving every table a scroll container, so a wide one never widens the page
function wrapTables(node: HastNode): void {
	if (!node.children) return;
	node.children = node.children.map((child) => {
		if (child.type === "element" && child.tagName === "table") {
			const wide = sizeTable(child);
			return el(
				"div",
				["research-table", ...(wide ? ["research-table-wide"] : [])],
				[child],
			);
		}
		wrapTables(child);
		return child;
	});
}

const textOf = (node: HastNode): string =>
	node.value ?? (node.children ?? []).map(textOf).join("");

const elements = (node: HastNode, ...tags: string[]): HastNode[] =>
	(node.children ?? []).filter((c) => tags.includes(c.tagName ?? ""));

// right-aligning columns of numbers, unless the Markdown chose an alignment
function alignNumbers(node: HastNode): void {
	if (node.tagName !== "table") {
		node.children?.forEach(alignNumbers);
		return;
	}
	const rows = elements(node, "thead", "tbody").flatMap((part) =>
		elements(part, "tr").map((row) => elements(row, "th", "td")),
	);
	const [head, ...body] = rows;
	// giving equal-width digits to numbers and to pairs such as "1,168 / 4,208"
	for (const cell of body.flat()) {
		const value = textOf(cell).trim();
		if (isNumeric(value) || /^[\d,]+ \/ [\d,]+/.test(value)) {
			cell.properties = { ...cell.properties, className: ["numeric"] };
		}
	}
	head?.forEach((_, i) => {
		const column = rows.map((row) => row[i]).filter(Boolean);
		if (
			i > 0 &&
			body.length > 0 &&
			body.every((row) => row[i] && isNumeric(textOf(row[i]))) &&
			column.every((cell) => !cell.properties?.align)
		) {
			column.forEach((cell) => {
				cell.properties = { ...cell.properties, align: "right" };
			});
		}
	});
}

const rehypeResearchTypography: Plugin<[], HastNode> = () => {
	return (tree, file) => {
		const filePath = String(file.path ?? file.history?.[0] ?? "");
		if (!filePath.includes("/src/content/research/")) return;
		plainNumbers(tree);
		captions(tree);
		headingNumbers(tree);
		arrows(tree);
		alignNumbers(tree);
		setAttributes(tree);
		wrapTables(tree);
		tree.children?.push(el("script", null, [text(scrollFocus)]));
	};
};

// https://astro.build/config
export default defineConfig({
	site: "https://sumit.ml",
	redirects: {
		"/research/who-ate-my-kv": "/research/vllm-prefix-cache-eviction/",
	},
	integrations: [
		mdx({
			remarkPlugins: [remarkMath, remarkPrettyArrows],
			rehypePlugins: [rehypeKatex, rehypeResearchTypography],
		}),
		sitemap({
			filter: (page) => !page.includes("/chiya") && !page.includes("/keybinds"),
		}),
		react(),
	],
	markdown: {
		shikiConfig: {
			themes: {
				light: "catppuccin-latte",
				dark: "catppuccin-mocha",
			},
			defaultColor: false,
			wrap: false,
		},
		remarkPlugins: [remarkMath, remarkPrettyArrows],
		rehypePlugins: [rehypeKatex],
	},
});
