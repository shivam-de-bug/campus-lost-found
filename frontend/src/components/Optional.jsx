import { Component } from "react";

// For a part that is loaded later: if that fails, only this part is replaced and not the whole page
export default class Optional extends Component {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.instead : this.props.children; }
}
