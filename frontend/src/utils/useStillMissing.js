import API from "../api/apiClient";
import { useToast } from "../components/ToastContext";

// Answers "Still missing?" about one of the user's own lost reports
export default function useStillMissing(onSaved) {
  const toast = useToast();
  const answer = async (item, stillMissing) => {
    try {
      await API.answerStillMissing(item.filename, stillMissing);
      toast.success(stillMissing ? "Thanks. Your report stays open." : "Good to hear! Your report is closed.");
      onSaved();
    } catch (err) {
      toast.failed("Could not save your answer", err, () => answer(item, stillMissing));
    }
  };
  return answer;
}
