import gym
import pygame
import numpy as np
from gym import spaces
import random
import os

# Custom Gym environment simulating dairy cow feeding for precision livestock management
class LivestockFeedingEnv(gym.Env):
    # Metadata specifying supported rendering modes
    metadata = {"render_modes": ["human", "ansi", "rgb_array"]}

    def __init__(self):
        super(LivestockFeedingEnv, self).__init__()
        # Define 7-dimensional continuous state space: [weight, age, welfare, recent_gain, temperature, lactation_stage, health]
        self.observation_space = spaces.Box(
            low=np.array([50, 0, 0, -30, 20, 0, 0]),  # Minimum values for state variables
            high=np.array([800, 20, 1, 30, 35, 3, 2]),  # Maximum values for state variables
            dtype=np.float32
        )
        # Define multi-discrete action space: [feed_type (3 options), feed_quantity (4 levels), water_provision (7 levels)]
        self.action_space = spaces.MultiDiscrete([3, 4, 7])
        # Define feed types with nutritional profiles (TDN: total digestible nutrients, CP: crude protein, DM: dry matter)
        self.feed_types = [
            {"name": "Tropical Grass/Silage", "TDN": 0.55, "CP": 0.10, "DM": 0.30},
            {"name": "Mixed Ration (Grass + Grains)", "TDN": 0.65, "CP": 0.14, "DM": 0.50},
            {"name": "Soybean Meal/Legume", "TDN": 0.75, "CP": 0.20, "DM": 0.90}
        ]
        # Initialize Pygame rendering attributes
        self.screen = None  # Pygame screen for rendering
        self.screen_width = 600  # Screen width in pixels
        self.screen_height = 400  # Screen height in pixels
        self.cow_images = {}  # Dictionary to store cow state images
        self.background_image = None  # Background pasture image
        self.sun_image = None  # Sun image for animation
        self.info = {}  # Dictionary to store step metrics (rewards, intakes, etc.)
        self.last_action = None  # Tracks last action for rendering
        self.state_delta = {}  # Tracks state changes for rendering
        self.cow_x = 50  # Initial x-position of cow
        self.cow_y = 200  # Initial y-position of cow
        self.current_cow_image_key = "idle"  # Current cow image for animation
        self.last_image_change_time = 0  # Timestamp of last image change
        self.image_change_interval = 1.5  # Seconds between cow image changes
        # Load images for rendering
        image_dir = os.path.join(os.path.expanduser("~/Documents/ML_Assignment"), "ml_images")
        # Load cow images for different states
        cow_states = ["idle", "rear", "relaxed", "sad", "side", "sleep"]
        for state in cow_states:
            path = os.path.join(image_dir, f"cow_{state}.png")
            try:
                self.cow_images[state] = pygame.image.load(path)
                self.cow_images[state] = pygame.transform.scale(self.cow_images[state], (160, 160))
                print(f"Successfully loaded cow_{state}.png from {path}")
            except pygame.error as e:
                print(f"Error loading cow_{state}.png from {path}: {e}")
                self.cow_images[state] = None
        # Load background image
        background_path = os.path.join(image_dir, "pasture.jpg")
        try:
            self.background_image = pygame.image.load(background_path)
            self.background_image = pygame.transform.scale(self.background_image, (self.screen_width, self.screen_height))
            print(f"Successfully loaded pasture.jpg from {background_path}")
        except pygame.error as e:
            print(f"Error loading pasture.jpg from {background_path}: {e}")
            self.background_image = None
        # Load sun image
        sun_path = os.path.join(image_dir, "sun.png")
        try:
            self.sun_image = pygame.image.load(sun_path)
            self.sun_image = pygame.transform.scale(self.sun_image, (90, 90))
            print(f"Successfully loaded sun.png from {sun_path}")
        except pygame.error as e:
            print(f"Error loading sun.png from {sun_path}: {e}")
            self.sun_image = None
        # Initialize environment state
        self.reset()

    # Reset environment to initial state for a new episode
    def reset(self):
        # Set initial conditions for a typical dairy cow
        weight = 400.0  # Initial weight: 400kg
        age = 2.0  # Initial age: 2 years
        pregnant = np.random.choice([0, 1], p=[0.2, 0.8])  # 80% chance of pregnancy
        # Initialize state vector
        self.state = np.array([
            weight,  # Weight in kg
            age,  # Age in years
            random.uniform(0.6, 0.8),  # Welfare score (0-1)
            0.0,  # Recent weight gain (kg/month)
            random.uniform(23, 31),  # Temperature (°C)
            0.0 if not pregnant else random.randint(0, 3),  # Lactation stage (0: dry, 1-3: early/mid/late)
            0.0  # Health status (0: healthy, 1: mildly ill, 2: severely ill)
        ])
        # Ensure weight is within bounds
        self.state[0] = min(800, max(50, self.state[0]))
        self.prev_weight = self.state[0]  # Store initial weight
        self.prev_feed_type = random.randint(0, 2)  # Random initial feed type
        self.step_count = 0  # Reset step counter
        self.low_water_steps = 0  # Reset consecutive low water steps
        self.ill_steps = 0  # Reset consecutive illness steps
        self.low_welfare_steps = 0  # Reset consecutive low welfare steps
        self.info = {}  # Clear step metrics
        self.last_action = None  # Clear last action
        self.state_delta = {}  # Clear state changes
        self.cow_x = 50  # Reset cow x-position
        self.cow_y = 200  # Reset cow y-position
        self.current_cow_image_key = "idle"  # Set initial cow image
        self.last_image_change_time = 0  # Reset image change timer
        return self.state

    # Execute one environment step based on the agent's action
    def step(self, action):
        # Unpack action: feed type, quantity, water provision
        feed_type, feed_quantity, water_provision = action
        feed_quantity = 500 + feed_quantity * 500  # Map to 500–2000 kg/month
        water_provision = (60 + water_provision * 20) * 30  # Map to 1800–5400 L/month
        feed_info = self.feed_types[feed_type]  # Retrieve feed nutritional data
        # Calculate nutrient intakes
        dm_intake = feed_quantity * feed_info["DM"]  # Dry matter intake (kg/month)
        tdn_intake = dm_intake * feed_info["TDN"]  # Total digestible nutrients (kg/month)
        cp_intake = dm_intake * feed_info["CP"]  # Crude protein intake (kg/month)
        # Calculate base milk yield based on cow weight
        base_yield = (self.state[0] / 500) * 15 * 30  # Baseline yield (L/month)
        # Compute CP requirements
        maintenance_cp = 0.03 * self.state[0] + 1.0  # Maintenance CP (kg/month)
        lactation_cp = 2.4 * (base_yield / 30) + 15 if self.state[5] > 0 else 0  # Lactation CP (kg/month)
        total_cp_required = maintenance_cp + lactation_cp
        cp_efficiency = min(1.0, cp_intake / total_cp_required)  # CP sufficiency ratio
        # Compute growth factor based on age
        growth_factor = max(0.2, 1.0 - 0.8 * (1 - np.exp(-self.state[1] / 1.5)))
        # Compute TDN requirements for maintenance
        maintenance_tdn = self.state[0] * 0.2 * (1.8 - growth_factor)  # Base TDN (kg/month)
        lactation_factor = 1.0 if self.state[5] == 0 else 1.2 if self.state[5] == 1 else 1.1 if self.state[5] == 2 else 1.05
        maintenance_tdn *= lactation_factor  # Adjust TDN for lactation
        # Reduce TDN needs if weight loss occurs in early lactation
        if self.state[5] == 1 and self.state[0] < self.prev_weight:
            maintenance_tdn *= 0.9
        temp = self.state[4]  # Current temperature
        temp_effect = 1.0  # Temperature effect on intake
        if temp > 25:
            # Adjust intake for high temperatures
            temp_effect = max(0.9, 1.0 - 0.02 * (temp - 25))
            dm_intake *= max(0.9, 1.0 - 0.01 * (temp - 25))
            tdn_intake = dm_intake * feed_info["TDN"] * (1.0 + 0.05 * feed_type)  # Boost TDN for higher feed types
        # Compute factors affecting milk yield
        tdn_factor = min(1.5, tdn_intake / (240 + 6 * (base_yield / 30)))  # TDN sufficiency
        cp_factor = min(1.5, cp_intake / (2.4 * (base_yield / 30) + 15))  # CP sufficiency
        lactation_factor = 1.5 if self.state[5] == 1 else 1.2 if self.state[5] == 2 else 0.8 if self.state[5] == 3 else 0.0  # Lactation stage effect
        health_penalty = 1.0 if self.state[6] == 0 else 0.9 if self.state[6] == 1 else 0.7  # Health impact
        # Calculate body condition score (BCS)
        bcs = min(9, max(1, 3 + (self.state[0] - 500) / 100))
        bcs_factor = 1.0 if 5 <= bcs < 8 else 0.9 if bcs < 5 else 0.95  # BCS effect
        # Compute water requirements and effect
        water_required = (5 * (self.state[0] / 100) + 3 * (base_yield / 30) + (2 * (temp - 20) if temp > 20 else 0)) * 30
        water_effect = min(1.0, water_provision / water_required)
        # Calculate final milk yield with all factors
        milk_yield = base_yield * tdn_factor * cp_factor * lactation_factor * health_penalty * water_effect * bcs_factor
        milk_yield = max(0, min(900, milk_yield))  # Clamp milk yield
        milk_reward = min(7.5, milk_yield * 0.0084) * 2  # Reward for milk production
        # Calculate weight gain
        weight_gain = (tdn_intake - maintenance_tdn) * growth_factor * cp_efficiency * water_effect * health_penalty * temp_effect
        weight_gain = min(30, max(-30, weight_gain))  # Clamp weight gain
        # Penalize weight gain for persistent low water provision
        if water_effect < 0.3:
            self.low_water_steps += 1
            if self.low_water_steps >= 2:
                weight_gain -= 10 * (0.3 - water_effect)
        else:
            self.low_water_steps = 0
        # Compute expected weight gain for reward calculation
        lactation_growth_factor = 0.5 if self.state[5] in [1, 2] else 0.8 if self.state[5] == 3 else 1.0
        expected_gain = max(0, 30 - (self.state[0] / 30)) * growth_factor * lactation_growth_factor
        growth_reward = max(0, 5 - abs(expected_gain - weight_gain) / 5) * 2  # Reward for achieving expected gain
        welfare_reward = self.state[2] * 2 if self.state[2] > 0.5 else 0  # Reward for high welfare
        water_reward = 0.5 if water_effect >= 0.75 else 0  # Reward for adequate water
        feed_reward = 0.5 if dm_intake >= 0.015 * self.state[0] * 30 else 0  # Reward for sufficient feed
        health_reward = 0.5 if self.state[6] == 0 else 0  # Reward for healthy status
        # Compute baseline reward based on nutrient targets
        baseline_reward = 0.0
        if self.state[5] in [0, 2, 3]:
            if self.state[5] == 0:  # Dry period
                tdn_target_min = 0.165 * self.state[0]
                tdn_target_max = 0.40 * self.state[0]
                cp_target_min = 0.024 * self.state[0]
                cp_target_max = 0.06 * self.state[0]
                reward_cap = 2.0
            elif self.state[5] == 2:  # Mid lactation
                tdn_target_min = 0.25 * self.state[0]
                tdn_target_max = 0.50 * self.state[0]
                cp_target_min = 0.06 * self.state[0]
                cp_target_max = 0.10 * self.state[0]
                reward_cap = 1.5
            else:  # Late lactation
                tdn_target_min = 0.20 * self.state[0]
                tdn_target_max = 0.45 * self.state[0]
                cp_target_min = 0.04 * self.state[0]
                cp_target_max = 0.08 * self.state[0]
                reward_cap = 2.0
            # Check if nutrient intakes meet targets
            tdn_ok = tdn_target_min <= tdn_intake <= tdn_target_max
            cp_ok = cp_target_min <= cp_intake <= cp_target_max
            tdn_mid = (tdn_target_min + tdn_target_max) / 2
            cp_mid = (cp_target_min + cp_target_max) / 2
            tdn_error = abs(tdn_intake - tdn_mid) / ((tdn_target_max - tdn_target_min) / 2)
            cp_error = abs(cp_intake - cp_mid) / ((cp_target_max - cp_target_min) / 2)
            baseline_reward = reward_cap if tdn_ok and cp_ok else max(0, reward_cap - 0.5 * (tdn_error + cp_error))
        # Apply penalties for suboptimal conditions
        penalty = 0
        if dm_intake > 0.03 * self.state[0] * 30 and weight_gain < expected_gain * 0.25:
            penalty -= 0.5 if self.state[1] < 2 else 1.0  # Penalty for overfeeding with low gain
        penalty -= dm_intake * 0.00067  # Feed cost penalty
        if dm_intake < 0.015 * self.state[0] * 30:
            penalty -= 0.5 if self.state[1] < 2 else 1.0  # Penalty for underfeeding
        if water_effect < 0.5:
            penalty -= 0.5  # Penalty for low water
        if self.state[5] == 1 and cp_intake < 0.08 * milk_yield + 15:
            penalty -= 0.6  # Penalty for low CP in early lactation
        if self.state[6] > 0 and self.ill_steps >= 3:
            penalty -= 0.5 if self.state[1] < 2 else 1.0  # Penalty for persistent illness
        if self.state[2] < 0.5 and self.low_welfare_steps >= 6:
            penalty -= 0.15 if self.state[1] < 2 else 0.25  # Penalty for persistent low welfare
        penalty = max(-4 if self.state[1] < 2 else -5, penalty)  # Cap penalty based on age
        # Compute total reward
        reward = growth_reward + welfare_reward + milk_reward + baseline_reward + water_reward + feed_reward + health_reward + penalty - 0.1

        # Store state changes for rendering
        prev_state = self.state.copy()
        prev_welfare = self.state[2]

        # Update state variables
        self.prev_weight = self.state[0]
        self.state[0] = max(50, min(800, self.state[0] + weight_gain))  # Update weight
        self.state[1] += 0.0833  # Increment age (1/12 year)
        self.state[3] = weight_gain  # Update recent gain
        # Compute welfare change based on environmental and nutritional factors
        feed_variety = 0.05 if feed_type != self.prev_feed_type else 0
        activity = 0.05 if weight_gain > 10 else -0.05 if weight_gain > 0 else -0.1
        temp_effect_welfare = -0.1 if temp > 30 else 0.05
        water_effect_welfare = -0.1 if water_effect < 0.5 else 0.1
        health_effect = -0.1 if self.state[6] > 0 else 0.05
        nutrition_effect = 0.05 if tdn_intake >= maintenance_tdn else -0.05
        welfare_change = feed_variety + activity + temp_effect_welfare + water_effect_welfare + health_effect + nutrition_effect
        self.state[2] = max(0, min(1, self.state[2] + welfare_change))  # Update welfare
        self.step_count += 1  # Increment step counter
        # Update temperature with seasonal variation
        lactation_cycle = self.step_count % 12
        base_temp = 27.0
        amplitude = 4.0
        seasonal_temp = base_temp + amplitude * np.sin(2 * np.pi * lactation_cycle / 12)
        noise = random.uniform(-1, 1)  # Add random noise
        self.state[4] = max(20, min(35, seasonal_temp + noise))  # Update temperature
        # Update lactation stage based on cycle
        if lactation_cycle <= 2:
            self.state[5] = 0  # Dry
        elif lactation_cycle <= 5:
            self.state[5] = 1  # Early lactation
        elif lactation_cycle <= 9:
            self.state[5] = 2  # Mid lactation
        else:
            self.state[5] = 3  # Late lactation
        # Update health based on risk factors
        health_risk = (
            0.3 * (1 - min(1, tdn_intake / maintenance_tdn)) +  # Nutrition risk
            0.3 * (1 - water_effect) +  # Water risk
            0.2 * (1 - self.state[2]) +  # Welfare risk
            0.2 * (1 if temp > 30 else 0) +  # Temperature risk
            0.2 * (1 - min(1, (bcs - 2) / 3)) if bcs < 5 else 0  # BCS risk
        )
        if health_risk < 0.5:
            self.state[6] = max(0, self.state[6] - 1)  # Improve health
        elif health_risk < 0.7:
            self.state[6] = 1  # Mildly ill
        else:
            self.state[6] = 2  # Severely ill
        # Track illness duration
        if self.state[6] > 0:
            self.ill_steps += 1
        else:
            self.ill_steps = 0
        # Track low welfare duration
        if self.state[2] < 0.5:
            self.low_welfare_steps += 1
        else:
            self.low_welfare_steps = 0
        self.prev_feed_type = feed_type  # Update previous feed type
        done = self.step_count >= 120  # Terminate episode after 120 steps (10 years)
        # Calculate feed effect for metrics
        dm_required = 0.015 * self.state[0] * 30
        feed_effect = min(1.0, dm_intake / dm_required)
        # Store step metrics
        info = {
            "growth_reward": growth_reward,
            "welfare_reward": welfare_reward,
            "milk_reward": milk_reward,
            "baseline_reward": baseline_reward,
            "water_reward": water_reward,
            "feed_reward": feed_reward,
            "health_reward": health_reward,
            "penalty": penalty,
            "tdn_intake": tdn_intake,
            "cp_intake": cp_intake,
            "dm_intake": dm_intake,
            "feed_name": feed_info["name"],
            "water_effect": water_effect,
            "feed_effect": feed_effect,
            "cp_required": 0.08 * milk_yield + 15 if self.state[5] == 1 else 0,
            "weight": self.state[0],
            "milk_yield": milk_yield
        }
        self.info = info

        # Store action and state changes for rendering
        self.last_action = {
            "feed_type": feed_info["name"],
            "feed_quantity": feed_quantity,
            "water_provision": water_provision
        }
        self.state_delta = {
            "weight_gain": self.state[0] - prev_state[0],
            "welfare_change": self.state[2] - prev_welfare,
            "milk_yield": milk_yield
        }

        # Update cow position randomly for rendering
        jump = random.uniform(50, 200) * random.choice([-1, 1])
        self.cow_x = max(10, min(400, self.cow_x + jump))

        return self.state, reward, done, info

    # Render the environment in specified mode
    def render(self, mode="ansi"):
        if mode == "ansi":
            # Print textual state and action information
            health_status = {0: "Healthy", 1: "Mildly Ill", 2: "Severely Ill"}[int(self.state[6])]
            lactation_status = {0: "Dry", 1: "Early", 2: "Mid", 3: "Late"}[int(self.state[5])]
            welfare_text = "Poor" if self.state[2] < 0.5 else "Good" if self.state[2] <= 0.7 else "Excellent"
            print(f"State: Weight={self.state[0]:.1f}kg, Age={self.state[1]:.1f}yr, Welfare={welfare_text}, "
                  f"Recent Gain={self.state[3]:.1f}kg/month, Temp={self.state[4]:.1f}°C, "
                  f"Lactation={lactation_status}, Health={health_status}")
            if self.last_action:
                print(f"Action: Feed={self.last_action['feed_type']} ({self.last_action['feed_quantity']:.1f}kg/month), "
                      f"Water={self.last_action['water_provision']}L/month")
                print(f"Changes: Weight Gain={self.state_delta['weight_gain']:.1f}kg/month, "
                      f"Welfare Change={self.state_delta['welfare_change']:.2f}, "
                      f"Milk Yield={self.state_delta['milk_yield']:.0f}L/month")
        elif mode in ["human", "rgb_array"]:
            # Initialize Pygame for human rendering
            if self.screen is None and mode == "human":
                pygame.init()
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
                pygame.display.set_caption("Livestock Feeding Environment")

            # Create rendering surface
            if mode == "rgb_array" or self.screen is None:
                surface = pygame.Surface((self.screen_width, self.screen_height))
            else:
                surface = self.screen

            # Draw background image or fallback
            if self.background_image:
                surface.blit(self.background_image, (0, 0))
            else:
                surface.fill((0, 128, 0))  # Green grass

            # Draw cow with size proportional to weight
            cow_size = 120 + (self.state[0] - 400) / 2.5
            cow_size = max(80, min(200, cow_size))
            self.cow_y = 195 - (cow_size - 90) * 0.5  # Adjust y-position for size
            # Select cow image based on state
            current_time = pygame.time.get_ticks() / 1000
            if self.state[6] >= 1 or self.state[2] < 0.5:  # Ill or low welfare
                self.current_cow_image_key = "sad"
                self.last_image_change_time = current_time
            elif self.state[2] > 0.7 and self.state[5] == 1:  # High welfare, early lactation
                self.current_cow_image_key = "rear"
                self.last_image_change_time = current_time
            else:  # Cycle through neutral images
                if current_time - self.last_image_change_time >= self.image_change_interval:
                    self.current_cow_image_key = random.choice(["sleep", "idle", "relaxed", "side"])
                    self.last_image_change_time = current_time
            cow_image = self.cow_images.get(self.current_cow_image_key)
            if not cow_image:
                cow_image = self.cow_images.get("side")  # Fallback image
            if cow_image:
                scaled_cow = pygame.transform.scale(cow_image, (int(cow_size), int(cow_size)))
                surface.blit(scaled_cow, (int(self.cow_x), int(self.cow_y)))
            else:
                # Fallback: draw circle colored by welfare
                cow_color = (0, 128, 0) if self.state[2] > 0.5 else (255, 0, 0)
                pygame.draw.circle(surface, cow_color, (int(self.cow_x + cow_size // 2), int(self.cow_y + cow_size // 2)), cow_size // 2)

            # Draw sun with animated position
            if self.sun_image:
                t = ((self.step_count % 30) // 5) / 6
                sun_x = 50 + 500 * t
                sun_y = 40 - 20 * np.cos(np.pi * t)
                surface.blit(self.sun_image, (int(sun_x), int(sun_y)))

            # Initialize font for text rendering
            font = pygame.font.SysFont("arial", 18)

            # Draw water and feed requirement bars
            bar_width = 150
            bar_height = 20
            water_effect = self.info.get("water_effect", 0.5)
            water_filled = int(water_effect * bar_width)
            pygame.draw.rect(surface, (0, 255, 0), (10, 10, water_filled, bar_height))  # Filled water bar
            pygame.draw.rect(surface, (128, 128, 128), (10 + water_filled, 10, bar_width - water_filled, bar_height))  # Unfilled
            pygame.draw.rect(surface, (0, 0, 0), (10, 10, bar_width, bar_height), 1)  # Border
            feed_effect = self.info.get("feed_effect", 0.5)
            feed_filled = int(feed_effect * bar_width)
            pygame.draw.rect(surface, (0, 255, 0), (10, 40, feed_filled, bar_height))  # Filled feed bar
            pygame.draw.rect(surface, (128, 128, 128), (10 + feed_filled, 40, bar_width - feed_filled, bar_height))  # Unfilled
            pygame.draw.rect(surface, (0, 0, 0), (10, 40, bar_width, bar_height), 1)  # Border
            water_label = font.render("Water", True, (0, 0, 0))
            food_label = font.render("Food", True, (0, 0, 0))
            surface.blit(water_label, (170, 10))
            surface.blit(food_label, (170, 40))

            # Draw info panel 1: weight, welfare, health
            info_rect_1 = pygame.Rect(10, 320, 140, 70)
            pygame.draw.rect(surface, (255, 255, 197, 200), info_rect_1)  # Light yellow background
            pygame.draw.rect(surface, (0, 0, 0), info_rect_1, 1)  # Border
            milk_yield = self.info.get("milk_reward", 0) / 0.0084 / 2
            health_status = {0: "Healthy", 1: "Mildly Ill", 2: "Severely Ill"}[int(self.state[6])]
            lactation_status = {0: "Dry", 1: "Early", 2: "Mid", 3: "Late"}[int(self.state[5])]
            welfare_text = "Poor" if self.state[2] < 0.5 else "Good" if self.state[2] <= 0.7 else "Excellent"
            info_lines_1 = [
                f"Weight: {self.state[0]:.1f}kg",
                f"Welfare: {welfare_text}",
                f"Health: {health_status}"
            ]
            for i, line in enumerate(info_lines_1):
                text_surface = font.render(line, True, (0, 0, 0))
                if text_surface.get_width() > 120:
                    surface.blit(text_surface, (150, 320 + i * 14))
                else:
                    surface.blit(text_surface, (20, 320 + i * 14))

            # Draw info panel 2: lactation, milk yield
            info_rect_2 = pygame.Rect(160, 320, 140, 70)
            pygame.draw.rect(surface, (255, 255, 197, 200), info_rect_2)  # Light yellow background
            pygame.draw.rect(surface, (0, 0, 0), info_rect_2, 1)  # Border
            info_lines_2 = [
                f"Lactation: {lactation_status}",
                f"Milk: {milk_yield:.0f}L/month"
            ]
            for i, line in enumerate(info_lines_2):
                text_surface = font.render(line, True, (0, 0, 0))
                if text_surface.get_width() > 120:
                    surface.blit(text_surface, (300, 320 + i * 14))
                else:
                    surface.blit(text_surface, (170, 320 + i * 14))

            # Draw action panel: feed type, quantity, water
            action_rect = pygame.Rect(310, 320, 280, 70)
            pygame.draw.rect(surface, (255, 255, 197, 200), action_rect)  # Light yellow background
            pygame.draw.rect(surface, (0, 0, 0), action_rect, 1)  # Border
            action_lines = []
            if self.last_action:
                action_lines = [
                    f"Feed: {self.last_action['feed_type']}",
                    f"Feed Quantity: {self.last_action['feed_quantity']:.1f}kg/month",
                    f"Water: {self.last_action['water_provision']}L/month",
                ]
            for i, line in enumerate(action_lines):
                text = font.render(line, True, (0, 0, 0))
                surface.blit(text, (320, 320 + i * 20))

            # Draw "Next Step" button for interactive rendering
            button_rect = pygame.Rect(480, 270, 100, 30)
            pygame.draw.rect(surface, (0, 255, 0), button_rect)
            button_text = font.render("Next Step", True, (0, 0, 0))
            surface.blit(button_text, (490, 275))

            # Return rendered output
            if mode == "rgb_array":
                return np.transpose(pygame.surfarray.array3d(surface), axes=(1, 0, 2))
            elif mode == "human":
                self.screen.blit(surface, (0, 0))
                pygame.display.flip()

            return button_rect

    # Clean up Pygame resources
    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None