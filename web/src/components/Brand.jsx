export default function Brand({ onClick }) {
  const Tag = onClick ? "button" : "span";
  return (
    <Tag className="brand" {...(onClick && { type: "button", onClick })}>
      <i className="brand-dot" />
      <span className="disp">LegalRAG Explore</span>
    </Tag>
  );
}
