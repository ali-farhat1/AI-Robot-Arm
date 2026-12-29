import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
from tf2_msgs.msg import TFMessage
from rclpy.duration import Duration
from scipy.spatial.transform import Rotation as R
import json
from pathlib import Path
from datetime import datetime
from robot_ai.llm.AI_client import GroqClient

# Face Recognizer
from robot_ai.utils.face_recognizer import FaceRecognizer


robot_actions = ["up_down", "right_left", "look_forward", "look_up", "look_down", "tilt_left", "tilt_right"]



class Brain(Node):
    def __init__(self):
        super().__init__('Brain')

        self.action_taker_publisher = self.create_publisher(String, '/actions_input', 10) # Publish Ai Actions

        self.robot_action = self.create_publisher(String, '/robot_action', 10) # AI controls Robot 

        # Skye Gets Ultrasonic Data
        self.ultrasonic_sub = self.create_subscription(Float32, "/ultrasonic_data", self.ultrasonic_callback, 10)

        # Skye Gets Live Cords of Robot Arm
        self.timer = self.create_timer(0.2, self.live_coords)

        # Talking to the AI
        self.ai_response_publisher = self.create_publisher(String, "/ai/response", 10)
        self.ai_request_subscriber = self.create_subscription(String, "/ai/request", self.ai_request_callback, 10)

        # Control Signals for code to communcaite
        self.control_pub = self.create_publisher(String, '/control_signal', 10)
        self.control_sub = self.create_subscription( String, '/control_signal', self.control_subscriber_callback, 10)

        # Status Update for UI
        self.ai_status_publisher = self.create_publisher(String, "/robot/status", 10)


        # AI Client
        self.client = GroqClient()

        # Face recognizer. recognize_with_camera() does the camera part
        # by itself, the brain only has to call it.
        try:
            self.face_recognizer = FaceRecognizer()
        except Exception as e:
            self.face_recognizer = None
            self.get_logger().error(f"Face recognition not available: {e}")

        # The first message of a session sends who Skye can see.
        self.session_started = False

        # Messages waiting to be processed
        self.pending_messages = []

        # Prevent repeatedly asking for an API key
        self.api_prompt_sent = False

        # Ask UI for API key if one is missing
        if self.client.NEED_API:
            self.request_api_key()


        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self
        )

        self.live_servo_coord_history = []
        # How much goes to AI
        self.servo_cord_history_limit = 20

        self.ultrasonic_history = []
        # How much goes to AI
        self.ultrasonic_history_limit = 20


    def ultrasonic_callback(self, distance):
        self.ultrasonic_history.append(float(distance.data))
        if len(self.ultrasonic_history) > self.ultrasonic_history_limit:
            self.ultrasonic_history.pop(0)



    def send_status(self, status):
        msg = String()
        msg.data = status
        self.ai_status_publisher.publish(msg)

    def take_action(self, Action):
        # Only real gesture names reach the arm. Anything else the LLM
        # invents is logged and dropped here, not silently ignored.
        if not isinstance(Action, str) or Action not in robot_actions:
            self.get_logger().warn(f"Dropping invalid robot action: {Action!r}")
            return
        msg = String()
        msg.data = Action
        self.robot_action.publish(msg)

    
    def control_publisher_formatter(self, message):
        msg = String()
        msg.data = "Sender: brain |" + message
        self.control_pub.publish(msg)


    def control_subscriber_callback(self, msg):

        data = msg.data
        sender_part, message = data.split("|", 1)

        sender = sender_part.replace("Sender:", "").strip().lower()
        message = message.strip()

        # Ignore messages sent by Brain
        if sender == "brain":
            return

        # Respond to UI heartbeat
        if sender == "ui" and message.startswith("BRAIN_PING:"):
            ping_id = message.split(":", 1)[1]
            self.control_publisher_formatter(f"BRAIN_PONG:{ping_id}")
            return

        self.get_logger().info(f"Received from {sender}: {message}")

        # UI says API key has been saved
        if message == "API_KEY_PROVIDED":
            self.process_pending_messages()


    
    def handle_api_key_provided(self):
        if self.ai_client.reload_api_key():

            self.api_prompt_sent = False

            self.process_pending_messages()

    
    def request_api_key(self):

        if self.api_prompt_sent:
            return
        

        self.control_publisher_formatter("API_KEY_ERROR")
        self.api_prompt_sent = True


    def save_ai_history(self, prompt, response):

        history_file = Path.home() / "ros2_arm" / "src" / "robot_ai" / "robot_ai" / "ai_chat_history.txt"

        try:
            timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")

            with open(history_file, "a", encoding="utf-8") as file:

                file.write("\n" + "=" * 60 + "\n")
                file.write(f"TIME: {timestamp}\n")
                file.write("-" * 60 + "\n")

                file.write("PROMPT:\n")
                file.write(str(prompt) + "\n\n")

                file.write("AI RESPONSE:\n")
                file.write(json.dumps(response, indent=4, ensure_ascii=False) 
                        if isinstance(response, (dict, list)) 
                        else str(response))

                file.write("\n" + "=" * 60 + "\n")

        except Exception as e:
            self.get_logger().error(f"Could not save AI history: {e}")


    def process_pending_messages(self):

        # Reload API key
        if not self.client.reload_api_key():
            return

        self.api_prompt_sent = False

        # Process messages in order
        while self.pending_messages:

            message = self.pending_messages[0]

            success = self.handle_user_message(
                message,
                from_queue=True
            )

            # Stop if processing failed; keep the message
            if not success:
                break

    

    def live_coords(self):

        frames = [
            "servo1_body_link",
            "servo2_body_link",
            "servo3_body_link",
            "servo4_body_link",
            "servo5_body_link"
        ]

        parent_links = [
            "base_link",
            "servo1_horn_link",
            "upper_arm_h_bracket_link",
            "forearm_cylinder_link",
            "wrist_bracket_link"
        ]
        coords_dict = {}

        for num, frame in enumerate(frames):
                try:
                    if not self.tf_buffer.can_transform(
                        parent_links[num],
                        frame,
                        rclpy.time.Time(),
                        timeout=Duration(seconds=1.0)
                    ):
                        continue

                    trans = self.tf_buffer.lookup_transform(
                        parent_links[num],
                        frame,
                        rclpy.time.Time()
                    )

                    # Store the x, y, z values in the dictionary
                    coords_dict[frame] = {
                        "parent_link": parent_links[num],
                        "x": trans.transform.translation.x,
                        "y": trans.transform.translation.y,
                        "z": trans.transform.translation.z
                    }


                except Exception as e:
                    return
            
        self.live_servo_coord_history.append(coords_dict)
        if len(self.live_servo_coord_history) > self.servo_cord_history_limit:
            self.live_servo_coord_history.pop(0)
    


    def ai_request_callback(self, msg):
        self.handle_user_message(msg.data)

    
    def handle_user_message(self, message, from_queue=False):

        # Check whether an API key is available
        if self.client.NEED_API:


            # Save the message if it hasn't already been queued
            if not from_queue:
                self.pending_messages.append(message)

            # Ask the UI for an API key
            self.request_api_key()

            return False

        # Process the message
        success = self.process_user_message(message)

        # If this was a queued message, remove it only after success
        if from_queue and success:
            self.pending_messages.pop(0)

        return success


    
    def recognize_face(self):
        """Look with the camera. Returns the people, or None if looking failed."""
        if self.face_recognizer is None:
            return None

        try:
            self.send_status("Looking")
            found = self.face_recognizer.recognize_with_camera()
        except Exception as e:
            self.get_logger().error(f"Could not recognize face: {e}")
            return None

        # The AI only needs who and how sure, not box coordinates.
        people = [{"name": person["name"], "score": person["score"]}
                  for person in found]
        self.get_logger().info(f"Face recognition: {people}")
        return people


    def process_user_message(self, message):

        # Beginning of a session: look once, and send who is there
        # together with the first message.
        looked_this_message = False
        if not self.session_started:
            self.session_started = True
            looked_this_message = True
            people = self.recognize_face()
            context = {"people_in_front_of_skye":
                       people if people else
                       "looking failed" if people is None
                       else "no face found in the photo"}
            response = self.ai_chat(message, addtional_ai_context=context)
        else:
            # Get initial AI response
            response = self.ai_chat(message)

        # Save every response received from the AI
        self.save_ai_history(message, response)

        if not response:
            return False

        # Resolve memories if needed
        response = self.resolve_memory(response)

        if not response:
            return False

        # Skye asked to use the face_recognize ability: look, send the
        # result back, and the follow-up is the real answer. Skipped if
        # the session-start look just happened, that result is fresh.
        # If the person directly asks Skye to look, do not rely on Skye
        # remembering to set the ability, look anyway.
        asked_to_look = any(word in message.lower() for word in
                            ("look", "recognize", "recognise", "who am i",
                             "who is this", "who are they", "face recogn"))
        if (response.get("abilities") == "face_recognize" or asked_to_look) \
                and not looked_this_message:
            people = self.recognize_face()
            context = {"face_recognition_result":
                       people if people else
                       "failed, camera did not return a photo"
                       if people is None
                       else "no face found in the photo"}
            response = self.ai_chat(
                prompt="Here is the face_recognize result. Answer the person now.",
                addtional_ai_context=context)

            if not response:
                return False

            # One look per message, so Skye cannot loop looking forever.
            response.pop("abilities", None)

            # The follow-up may still want a memory.
            response = self.resolve_memory(response)

            if not response:
                return False

        # Execute robot actions
        # action_sequence must be a list of gesture names. A bare string
        # would otherwise iterate character by character and do nothing.
        sequence = response.get("action_sequence", [])
        if isinstance(sequence, list):
            for action in sequence:
                self.take_action(action)
        elif sequence:
            self.get_logger().warn(
                f"Dropping non-list action_sequence: {sequence!r}")

        # Send response to UI
        msg = String()
        msg.data = json.dumps(response)

        self.ai_response_publisher.publish(msg)

        return True



    def resolve_memory(self, response, previous_memory=None, depth=0):

        query = response.get("memory_query")

        if not query:
            return response

        self.send_status("Searching Memory")

        memory_result = self.client.recall_memory(query)
        self.get_logger().info(f"Memory Result: {memory_result}")

        # Build up a clean list of memory fragments instead of concatenating strings
        memory_chunks = list(previous_memory) if previous_memory else []
        found_something = bool(memory_result)
        if found_something:
            memory_chunks.append(memory_result)

        at_cap = depth >= 2

        context = {
            "recalled_memory": memory_chunks,
            "memory_found": bool(memory_chunks),
        }

        if at_cap:
            context["memory_search_limit_reached"] = True
            if memory_chunks:
                prompt = (
                    "This is the last memory search you can do right now. "
                    "Answer using only what is in recalled_memory, even if it's incomplete or uncertain."
                )
            else:
                prompt = (
                    "This is the last memory search you can do right now, and nothing was found. "
                    "Do not invent a memory. Say plainly that you don't recall this."
                )
        elif not found_something:
            prompt = (
                "This search found nothing new. Do not invent a memory. "
                "You may try another memory_query if something else is worth checking, "
                "or answer honestly that you don't recall it."
            )
        else:
            prompt = "Here is what you recalled."

        followup = self.ai_chat(prompt=prompt, addtional_ai_context=context)

        if not followup:
            return None

        if at_cap or not followup.get("memory_query"):
            self.send_status("Got Memory")
            return followup

        return self.resolve_memory(followup, previous_memory=memory_chunks, depth=depth + 1)

            
            
    def ai_chat(self, prompt, addtional_ai_context = ""):
        try:
            context = {}
            if self.live_servo_coord_history:
                context[f"Robot Tf Reading from {self.servo_cord_history_limit} ticks ago to now"] = self.live_servo_coord_history
            if self.ultrasonic_history:
                context[f"Robot Ultrasonic Reading from {self.servo_cord_history_limit} ticks ago to now"] = self.ultrasonic_history
            if addtional_ai_context:
                context.update(addtional_ai_context)

            self.send_status("Getting Response")

            response = self.client.chat_main(prompt=prompt, addtional_ai_context=context)


            return response

        except Exception as e:
            msg = String()
            msg.data = "Error: " + str(e)

            self.ai_response_publisher.publish(msg)

            return None

        

        

    
    def test(self):
        user_input = input("You: ")

        try:
            addtional_ai_context =  {"Current Robot Tf Reading: " : self.live_servo_coord_history}
            response = self.client.chat_main(
                prompt=user_input,
                addtional_ai_context= addtional_ai_context
            )

            self.get_logger().info("AI:", response)

            if response["action_sequence"]:
                for action in response["action_sequence"]:
                    self.take_action(action)
        
        except Exception as e:
            self.get_logger().error("Error:", e)
        


def main():
    rclpy.init()
    node = Brain()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()