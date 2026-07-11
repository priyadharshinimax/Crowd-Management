import collections
import numpy as np

class CrowdAnalyzer:
    def __init__(self, history_size=10):
        self.history = collections.deque(maxlen=history_size)
        # Thresholds - adjust based on your location
        self.LOW_MAX = 10
        self.MEDIUM_MAX = 25
        self.trend_threshold = 10.0  # 10% change threshold for trend

    def get_density(self, count):
        """Classify crowd density based on person count."""
        if count <= self.LOW_MAX:
            return "LOW"
        elif count <= self.MEDIUM_MAX:
            return "MEDIUM"
        else:
            return "HIGH"

    def update_history(self, count):
        """Add new count to history."""
        self.history.append(count)

    def get_prediction(self):
        """Improved trend prediction using linear regression."""
        if len(self.history) < 2:
            return "Stable"
        
        history_list = list(self.history)
        
        # Use linear regression for better trend detection
        if len(history_list) >= 3:
            x = np.arange(len(history_list))
            y = np.array(history_list, dtype=float)
            
            # Calculate slope using least squares fit
            coefficients = np.polyfit(x, y, 1)
            slope = coefficients[0]
            
            # Use average to determine change magnitude
            avg_count = np.mean(y)
            if avg_count < 1:
                avg_count = 1  # Avoid division by zero
            
            change_percent = (slope / avg_count) * 100
            
            if change_percent > self.trend_threshold:
                return "Increasing"
            elif change_percent < -self.trend_threshold:
                return "Decreasing"
            else:
                return "Stable"
        else:
            # Fallback for small history
            start_count = history_list[0]
            end_count = history_list[-1]
            diff = end_count - start_count
            
            if diff > 2:
                return "Increasing"
            elif diff < -2:
                return "Decreasing"
            else:
                return "Stable"

    def check_alert(self, density, count=None, prediction=None):
        """Check if alert should be triggered for crowd pressure or growth."""
        if density == "HIGH":
            return "ALERT: Capacity limit exceeded! High density detected."

        if density == "MEDIUM" and prediction == "Increasing":
            return "WARNING: Crowd is growing quickly. Monitor the area closely."

        if count is not None and count >= max(1, self.MEDIUM_MAX - 3) and prediction != "Decreasing":
            return "WARNING: Crowd is approaching high density."

        return None
