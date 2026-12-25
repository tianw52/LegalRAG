// The buttons of a map you can move, the same on Home and in Similar cases.
export default function MapZoom({ onIn, onOut, onReset }) {
  return (
    <div className="map-zoom" role="group" aria-label="Map view">
      <button type="button" className="pill" aria-label="Zoom in" onClick={onIn}>+</button>
      <button type="button" className="pill" aria-label="Zoom out" onClick={onOut}>−</button>
      <button type="button" className="pill" onClick={onReset}>Reset</button>
    </div>
  );
}
