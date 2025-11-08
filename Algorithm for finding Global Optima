# AROF


import random

import numpy as np

import copy

# Config 클래스와 MockSystemInterface 클래스는 이전과 동일합니다.

class Config:

    def __init__(self, n_dims, initial_values=None):

        self.n_dims = n_dims

        self.bounds = (-32.768, 32.768)

        if initial_values is not None:

            self.params = np.array(initial_values, dtype=float)

        else:

            self.params = np.zeros(n_dims, dtype=float)

    

    def get_params_array(self): return self.params

    def set_params_array(self, values): self.params = np.clip(values, self.bounds[0], self.bounds[1])

    def __repr__(self):

        param_str = ", ".join([f"x{i+1}={val:.3f}" for i, val in enumerate(self.params)])

        return f"Config({param_str})"

class MockSystemInterface:

    def __init__(self, initial_config): self.current_config = initial_config

    def get_current_config(self): return copy.deepcopy(self.current_config)

    def get_last_known_good_config(self):

        return Config(n_dims=self.current_config.n_dims, initial_values=[5.0, 5.0])


# ==============================================================================

# [업그레이드된 부분] Health Score를 100점 만점으로 정규화하는 샌드박스

# ==============================================================================

class NormalizedAckleySandbox:

    WORST_POSSIBLE_VALUE = 22.0  # 탐색 공간 내에서 Ackley 함수의 이론상 최악의 값 (근사치)

    def ackley_function(self, x):

        n = len(x)

        a, b, c = 20, 0.2, 2 * np.pi

        sum1 = np.sum(x**2)

        sum2 = np.sum(np.cos(c * x))

        term1 = -a * np.exp(-b * np.sqrt(sum1 / n))

        term2 = -np.exp(sum2 / n)

        return term1 + term2 + a + np.e

    def run_simulation(self, config):

        params = config.get_params_array()

        ackley_value = self.ackley_function(params)

        

        # 정규화 공식 적용: 최소화 문제를 0~100점 척도의 최대화 문제로 변환

        # ackley_value가 0에 가까울수록 100점에, WORST_POSSIBLE_VALUE에 가까울수록 0점에 수렴

        normalized_score = 100 * (1 - (ackley_value / self.WORST_POSSIBLE_VALUE))

        

        # 점수가 0점 밑으로 내려가지 않도록 보장

        health_score = max(0, normalized_score)

        

        return {'health_score': health_score}

# ==============================================================================

# AROF 핵심 알고리즘 (이전 코드와 100% 동일, 수정 없음)

# ==============================================================================

class AROF:

    def __init__(self, system_interface, sandbox_env):

        self.system = system_interface

        self.sandbox = sandbox_env

        self.population = []

        self.golden_config = self.system.get_last_known_good_config()

    def _calculate_health_score(self, config):

        metrics = self.sandbox.run_simulation(config)

        return metrics['health_score']

    def _initialize_population(self, faulty_config, size=100):

        print("AROF: 100점 만점 척도 환경에 대한 초기 집단을 생성합니다...")

        self.population = [faulty_config, self.golden_config]

        for _ in range(size - 2):

            random_vals = np.random.uniform(self.golden_config.bounds[0], self.golden_config.bounds[1], self.golden_config.n_dims)

            self.population.append(Config(self.golden_config.n_dims, random_vals))

        print(f"AROF: {size}개의 초기 설정(유전자)이 생성되었습니다.")

    def _select_parents(self, scores):

        sorted_population = [p for _, p in sorted(zip(scores, self.population), key=lambda pair: pair[0], reverse=True)]

        return sorted_population[:max(2, int(len(self.population) * 0.4))]

    def _crossover(self, parent1, parent2):

        p1_vals, p2_vals = parent1.get_params_array(), parent2.get_params_array()

        crossover_point = random.randint(1, len(p1_vals) - 1)

        child_vals = np.concatenate([p1_vals[:crossover_point], p2_vals[crossover_point:]])

        return Config(parent1.n_dims, child_vals)

    def _mutate(self, config, mutation_rate=0.4, mutation_strength=0.5):

        if random.random() < mutation_rate:

            params = config.get_params_array()

            mutation = np.random.normal(0, mutation_strength, len(params))

            config.set_params_array(params + mutation)

        return config

    def run_evolution_cycle(self, max_generations=100, target_score=99.9):

        print("\n===== AROF 100점 만점 척도 기반 자율 최적화 테스트 시작 =====")

        faulty_config = self.system.get_current_config()

        print(f"오류(비최적) 상태 감지! 현재 설정: {faulty_config}, 초기 점수: {self._calculate_health_score(faulty_config):.2f} / 100")

        self._initialize_population(faulty_config)

        best_score_so_far = 0

        for gen in range(max_generations):

            scores = [self._calculate_health_score(config) for config in self.population]

            best_gen_score = max(scores)

            if best_gen_score > best_score_so_far:

                best_score_so_far = best_gen_score

                best_individual = self.population[np.argmax(scores)]

                print(f"세대 {gen+1:3d}: 최고 점수 = {best_score_so_far:.3f} / 100 | 최적해 근사치: {best_individual}")

            if best_score_so_far >= target_score:

                print("\n목표 점수 도달! 전역 최적점을 성공적으로 찾았습니다.")

                break

            parents = self._select_parents(scores)

            next_generation = parents[:2] 

            while len(next_generation) < len(self.population):

                p1, p2 = random.sample(parents, 2)

                child = self._crossover(p1, p2)

                child = self._mutate(child)

                next_generation.append(child)

            self.population = next_generation

        if best_score_so_far < target_score:

            print("\n최대 세대 도달. 탐색을 종료합니다.")

        final_scores = [self._calculate_health_score(config) for config in self.population]

        best_config = self.population[np.argmax(final_scores)]

        self.propose_and_deploy(best_config)

    def propose_and_deploy(self, best_config):

        print("\n===== 테스트 종료: 최종 결과 (100점 만점 기준) =====")

        final_score = self._calculate_health_score(best_config)

        ackley_val = self.sandbox.ackley_function(best_config.get_params_array())

        print(f"최종 발견된 최적 설정: {best_config}")

        print(f"해당 지점의 Health Score: {final_score:.4f} / 100")

        print(f"해당 지점의 원본 Ackley 함수 값: {ackley_val:.6f}")

        print("======================================================")

# --- 메인 실행 부분 ---

if __name__ == "__main__":

    faulty_config = Config(n_dims=2, initial_values=[15.0, -10.0])

    system = MockSystemInterface(initial_config=faulty_config)

    

    # 업그레이드된 정규화 샌드박스 사용

    sandbox = NormalizedAckleySandbox()

    

    arof_agent = AROF(system, sandbox)

    arof_agent.run_evolution_cycle()
