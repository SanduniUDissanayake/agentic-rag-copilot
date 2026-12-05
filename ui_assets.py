"""Static UI assets (inline SVG) for the Streamlit app."""

# Original mark: rounded square, indigo-to-teal gradient, three rising bars
# with a trend line over them. Kept on one line so Markdown never splits it.
LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" '
    'role="img" aria-label="Annual Report Copilot logo">'
    '<defs><linearGradient id="arcLogoGrad" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#6D5DFC"/><stop offset="1" stop-color="#22C1C3"/>'
    "</linearGradient></defs>"
    '<rect x="2" y="2" width="60" height="60" rx="16" fill="url(#arcLogoGrad)"/>'
    '<rect x="15" y="36" width="8" height="14" rx="2.5" fill="#fff" fill-opacity=".75"/>'
    '<rect x="28" y="28" width="8" height="22" rx="2.5" fill="#fff" fill-opacity=".88"/>'
    '<rect x="41" y="19" width="8" height="31" rx="2.5" fill="#fff"/>'
    '<path d="M13 30 L27 21 L35 25 L50 12" fill="none" stroke="#fff" '
    'stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="50" cy="12" r="3.2" fill="#fff"/>'
    "</svg>"
)
