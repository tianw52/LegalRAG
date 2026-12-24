import { Component } from "react";

export default class TabBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    console.error("Tab failed to render:", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <section className="band">
        <div className="band-body" role="alert">
          <p>This tab could not be shown. The other tabs still work.</p>
          <button type="button" className="btn ghost small" onClick={() => this.setState({ error: null })}>Try again</button>
        </div>
      </section>
    );
  }
}
